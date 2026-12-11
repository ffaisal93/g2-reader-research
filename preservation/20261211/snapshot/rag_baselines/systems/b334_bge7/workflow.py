"""Bounded automatic smoke -> full generation -> anonymous grading."""
import fcntl
import json
import subprocess
import time
from systems.b334_bge7.run import ROOT, HERE, FAMILIES, METHODS, read, atomic, stem, prepare


def queue():
    return [s.split('|') for s in subprocess.check_output(['squeue', '-h', '-r', '-u', 'faisalf', '-o', '%i|%T|%b'], text=True).splitlines() if s.strip() and 'gpu' in s.split('|')[2].lower()]


def submit(script, ids):
    with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ids = ids[:max(0, 25 - len(queue()))]
        if not ids:
            return None
        job = subprocess.check_output(['sbatch', '--parsable', '--array=' + ','.join(map(str, ids)), str(HERE / 'frontier' / script)], text=True).strip().split(';')[0]
        return dict(job=job, indices=ids, unix=time.time())


def stage(state, name, total, complete, active, script, max_attempts=2):
    submissions = state.setdefault(name + '_submissions', [])
    running = {i for s in submissions for i in s['indices'] if s['job'] + '_' + str(i) in active}
    attempts = {i: sum(i in s['indices'] for s in submissions) for i in range(total)}
    failed = [i for i in range(total) if i not in complete and i not in running and attempts[i] >= max_attempts]
    if failed:
        state.update(phase='requires_' + name + '_failure_review', failed_tasks=failed)
        return 'failed'
    pending = [i for i in range(total) if i not in complete and i not in running]
    pending.sort(key=lambda i: (attempts[i], i))
    submission = submit(script, pending)
    if submission:
        submissions.append(submission)
    return 'done' if len(complete) == total else 'running'


def step():
    from systems.b334_bge7.report import main as report
    state = json.loads((HERE / 'STATE.json').read_text()) if (HERE / 'STATE.json').exists() else {}
    active = {r[0] for r in queue()}
    smoke = read(HERE / 'SMOKE_INPUTS.jsonl')
    done = {i for i, family in enumerate(FAMILIES) if all((HERE / 'smoke' / family / stem(r)).exists() for r in smoke)}
    status = stage(state, 'smoke', 3, done, active, 'smoke.sbatch', max_attempts=1)
    state['phase'] = 'smoke_acquisition' if status == 'running' else state.get('phase', 'smoke_complete')
    finished = status == 'failed'
    if status == 'done':
        for family in FAMILIES:
            for row in smoke:
                value = json.loads((HERE / 'smoke' / family / stem(row)).read_text())
                assert value['complete'] and set(value['modes']) == set(METHODS)
                for method in METHODS:
                    v = value['modes'][method]
                    assert v['trace']
                    if method != 'compiled':
                        assert len(v['trace']) == {'text_rag': 1, 'visdom': 3, 'dr_vt': 6}[method]
                    assert all(t.get('finish_reason') in ['stop', 'length'] for t in v['trace'] if not t['stage'].startswith('critic_'))
        rows = read(HERE / 'INPUTS.jsonl')
        files = {f: {p.name for p in (HERE / 'full' / f).glob('*.json')} for f in FAMILIES}
        done = {i for i in range(144) if all(stem(r) in files[FAMILIES[i % 3]] for worker in range(4) for r in rows[4 * (i // 3) + worker::192])}
        status = stage(state, 'full', 144, done, active, 'full.sbatch')
        state['counts'] = {f: len(files[f]) for f in FAMILIES}
        if status != 'failed':
            state['phase'] = 'full_acquisition'
        finished = status == 'failed'
        if status == 'done':
            from systems.b334_bge7.grade import prepare as prepare_grade
            if not (HERE / 'teacher/PREPARATION.json').exists():
                prepare_grade()
            done = {i for i in range(16) if (HERE / 'teacher' / ('COMPLETE_' + str(i) + '.json')).exists()}
            status = stage(state, 'grade', 16, done, active, 'grade.sbatch')
            if status != 'failed':
                state['phase'] = 'complete' if status == 'done' else 'offline_grading'
            finished = status in ['done', 'failed']
    state['unix'] = time.time()
    atomic(HERE / 'STATE.json', state)
    report()
    print(json.dumps({k: state[k] for k in ['phase', 'counts'] if k in state}), flush=True)
    return finished


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE / 'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        while not step():
            time.sleep(10)


if __name__ == '__main__':
    main()
