"""After B340: smoke -> missing QA/training -> calibration -> grading -> audit."""
import fcntl
import hashlib
import json
import os
import subprocess
import time
import traceback
from functools import lru_cache
from systems.b339_complete_model_suite.common import *
from systems.b335_g2_qwen35_4b.workflow import queue

CPU_PHASES = {'assemble_cpu', 'postfit_cpu'}


@lru_cache(maxsize=None)
def input_rows(filename):
    # These manifests are immutable after preparation. Repeatedly decoding
    # the 51 MB benchmark once per unfinished task delays all submissions.
    return read(HERE / filename)


def tasks():
    out = [dict(phase='embed', family='q3', batch=0, batches=1),
           dict(phase='assemble_cpu', family='q3', batch=0, batches=1)]
    for family in NEW:
        out.append(dict(phase='dev_smoke', family=family, batch=0, batches=1))
        out.extend(dict(phase='dev', family=family, batch=i, batches=12) for i in range(12))
        out.extend(dict(phase='development_teacher', family=family, batch=i, batches=4) for i in range(4))
        out.append(dict(phase='train', family=family, batch=0, batches=1))
        out.extend(dict(phase='features', family=family, batch=i, batches=8) for i in range(8))
        out.append(dict(phase='postfit_cpu', family=family, batch=0, batches=1))
    for family in MODELS:
        out.append(dict(phase='full_smoke', family=family, batch=0, batches=1))
        out.extend(dict(phase='full', family=family, batch=i, batches=48) for i in range(48))
    out.extend(dict(phase='evaluation_teacher', family='q3', batch=i, batches=8) for i in range(8))
    out.append(dict(phase='fixed_smoke', family='q3vl_32b', batch=0, batches=1))
    out.extend(dict(phase='fixed', family='q3vl_32b', batch=i, batches=48) for i in range(48))
    for i, task in enumerate(out):
        task['id'] = i
        path = HERE / 'tasks' / (str(i) + '.json')
        if path.exists():
            assert json.loads(path.read_text()) == task
        else:
            atomic(path, task)
    return out


def nworkers(family, phase):
    tp = MODELS[family]['tp']
    return 8//(tp*2 if phase.startswith('full') else tp)


def assigned(task, rows):
    count = nworkers(task['family'], task['phase'])
    return [row for w in range(count) for row in rows[task['batch']*count+w::task['batches']*count]]


def finished(task):
    phase, family = task['phase'], task['family']
    if phase == 'embed':
        return all((HERE/'development_embeddings'/(split+'_'+str(i)+'.npz')).exists() for split in ['fit', 'cal'] for i in range(8))
    if phase == 'assemble_cpu':
        return (HERE/'DEVELOPMENT_READY.json').exists()
    if phase in ['dev', 'dev_smoke']:
        if not (HERE/'DEVELOPMENT_READY.json').exists():
            return False
        rows = input_rows('DEVELOPMENT_INPUTS.jsonl')
        if phase == 'dev_smoke':
            rows = [rows[0], next(r for r in rows if r['curriculum'] != rows[0]['curriculum'])]
        else:
            rows = assigned(task, rows)
        return all((HERE/'dev'/family/stem(r)).exists() and json.loads((HERE/'dev'/family/stem(r)).read_text()).get('complete') for r in rows)
    if phase == 'development_teacher':
        return (HERE/'development_teacher'/family/('COMPLETE_'+str(task['batch'])+'.json')).exists()
    if phase == 'train':
        return (HERE/'training'/family/'TRAINING_COMPLETE.json').exists()
    if phase == 'features':
        if not (HERE/'DEVELOPMENT_READY.json').exists():
            return False
        return all((HERE/'features'/family/stem(r)).exists() for r in assigned(task, input_rows('DEVELOPMENT_INPUTS.jsonl')))
    if phase == 'postfit_cpu':
        return (HERE/'frozen'/(family+'_FROZEN.json')).exists()
    if phase in ['full', 'full_smoke', 'fixed', 'fixed_smoke']:
        is_smoke = phase.endswith('_smoke')
        is_fixed = phase.startswith('fixed')
        rows = input_rows('SMOKE_INPUTS.jsonl' if is_smoke else 'INPUTS.jsonl')
        if not is_smoke:
            rows = assigned(task, rows)
        category = ('fixed_smoke' if is_smoke else 'fixed') if is_fixed else ('smoke' if is_smoke else 'full')
        folder = HERE/category/family
        for row in rows:
            p = folder/stem(row)
            if not p.exists():
                return False
            value = json.loads(p.read_text())
            expected = [m for m in missing_methods(family) if m in FIXED] if is_fixed else missing_methods(family)
            if not value.get('complete') or set(value['modes']) != set(expected):
                return False
            if is_smoke:
                for mode in value['modes'].values():
                    assert isinstance(mode['answer'], str) and mode['wall_seconds'] >= 0
                    for score in mode.get('scores', {}).values():
                        assert all(0 <= v <= 1 for v in score['quality_probabilities'])
        return True
    if phase == 'evaluation_teacher':
        return (HERE/'teacher'/('COMPLETE_'+str(task['batch'])+'.json')).exists()
    raise ValueError(phase)


def ready(task, definitions, done):
    phase, family = task['phase'], task['family']
    def all_done(kind, target=None):
        return all(t['id'] in done for t in definitions if t['phase'] == kind and (target is None or t['family'] == target))
    if phase == 'embed':
        return True
    if phase == 'assemble_cpu':
        return all_done('embed')
    if phase == 'dev_smoke':
        return all_done('assemble_cpu')
    if phase == 'dev':
        return all_done('dev_smoke', family)
    if phase == 'development_teacher':
        return all_done('dev', family)
    if phase == 'train':
        return all_done('development_teacher', family)
    if phase == 'features':
        return all_done('train', family)
    if phase == 'postfit_cpu':
        return all_done('features', family)
    if phase == 'fixed_smoke':
        return True
    if phase == 'fixed':
        return all_done('fixed_smoke', family)
    if phase == 'full_smoke':
        return (MODELS[family]['old'] or all_done('postfit_cpu', family)) and (family != 'q3vl_32b' or all_done('fixed', family))
    if phase == 'full':
        return all_done('full_smoke', family)
    if phase == 'evaluation_teacher':
        return all_done('full')
    return False


def submit(definitions, state, candidate_ids, cpu=False):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = queue()
        relevant = [r for r in current if ('gpu' not in r[2].lower()) == cpu]
        ids = candidate_ids[:max(0, 25-len(relevant))]
        if not ids:
            return
        options = []
        if not cpu and not any('extended' in r[3].split(',') for r in relevant):
            ids = ids[:1]
            options = ['--partition=extended']
        if not cpu and all(definitions[i]['phase'] == 'full' for i in ids):
            options += ['--time=00:45:00', '--time-min=00:20:00']
        for i in ids:
            if definitions[i]['phase'] == 'train':
                from systems.b339_complete_model_suite.teacher import training_rows
                training_rows(definitions[i]['family'])
        script = HERE/'frontier'/('cpu.sbatch' if cpu else 'batch.sbatch')
        result = subprocess.run(['sbatch', '--parsable', *options, '--array='+','.join(map(str, ids)), str(script)],
            capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        record = dict(job=result.stdout.strip().split(';')[0], ids=ids, cpu=cpu, unix=time.time())
        state.setdefault('submissions', []).append(record)
        atomic(HERE/'STATE.json', state)
        print(json.dumps(dict(submitted=record)), flush=True)


def step(state, definitions):
    dependency = DEPENDENCY/'FINAL_AUDIT.json'
    if not dependency.exists() or not json.loads(dependency.read_text()).get('complete'):
        state.update(phase='waiting_for_global_graph_experiment', dependency=str(dependency))
        return False
    state['dependency_verified'] = True
    active = {r[0] for r in queue()}
    signature = hashlib.sha256(json.dumps(definitions, sort_keys=True).encode()).hexdigest()
    cached = set(state.get('verified_completed_task_ids', [])) if state.get('verified_task_definition_sha256') == signature else set()
    assert cached <= {t['id'] for t in definitions}
    # Published outputs are immutable. The final audit still rereads all files.
    done = cached | {t['id'] for t in definitions if t['id'] not in cached and finished(t)}
    state['verified_completed_task_ids'] = sorted(done)
    state['verified_task_definition_sha256'] = signature
    running = {i for r in state.get('submissions', []) for i in r['ids'] if r['job']+'_'+str(i) in active}
    attempts = {t['id']: sum(t['id'] in r['ids'] for r in state.get('submissions', [])) for t in definitions}
    failed = [i for i, n in attempts.items() if n >= 8 and i not in done and i not in running]
    if failed:
        raise RuntimeError('Retries exhausted: '+str([definitions[i] for i in failed]))
    priority = dict(embed=0, assemble_cpu=0, dev_smoke=1, dev=2, development_teacher=3,
        train=4, features=5, postfit_cpu=5, full_smoke=6, fixed_smoke=6, fixed=7, full=7, evaluation_teacher=8)
    eligible = [t['id'] for t in definitions if t['id'] not in done and t['id'] not in running and ready(t, definitions, done)]
    eligible.sort(key=lambda i: (priority[definitions[i]['phase']], not bool(attempts[i]), attempts[i], definitions[i]['batch'], i))
    for cpu in [False, True]:
        submit(definitions, state, [i for i in eligible if (definitions[i]['phase'] in CPU_PHASES) == cpu], cpu)
    state.update(phase='evaluating_missing_cells', completed_tasks=len(done), expected_tasks=len(definitions),
        completed_qa_by_model={f: len(list((HERE/'full'/f).glob('*.json'))) for f in MODELS},
        trained_new_models=[f for f in NEW if (HERE/'frozen'/(f+'_FROZEN.json')).exists()])
    if len(done) == len(definitions):
        from systems.b339_complete_model_suite.audit import main as audit
        audit()
        state['phase'] = 'complete'
        return True
    return False


def main():
    from systems.b339_complete_model_suite.report import main as report
    definitions = tasks()
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state = json.loads((HERE/'STATE.json').read_text())
            try:
                complete = step(state, definitions)
            except Exception:
                error = traceback.format_exc()
                print(error, flush=True)
                state.update(last_error=error, last_error_unix=time.time())
                if 'Retries exhausted' in error:
                    state['phase'] = 'needs_repair'
                    atomic(HERE/'STATE.json', state)
                    report(state)
                    raise
                complete = False
            state['unix'] = time.time()
            atomic(HERE/'STATE.json', state)
            if complete or time.time()-state.get('last_report_unix', 0) >= 120:
                report(state)
                state['last_report_unix'] = time.time()
                atomic(HERE/'STATE.json', state)
            if complete:
                return
            time.sleep(30)


if __name__ == '__main__':
    main()
