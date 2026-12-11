"""Resumable addition with20 expanded user jobs max, no performance selection."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from systems.b324_clean_global_options.run import HERE, ROOT, FAMILIES, read, atomic
from systems.b292_trained_source_critic.workflow import queue


def step():
    with (HERE / 'WORKFLOW.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        s = json.loads((HERE / 'STATE.json').read_text())
        s.setdefault('feature_jobs', [])
        parent = json.loads((ROOT / 'experiments/b323_drvt_completion/STATE.json').read_text())
        if parent['phase'] != 'complete':
            s.update(phase='wait_for_full_DRVT_comparison', unix=time.time())
            atomic(HERE / 'STATE.json', s)
            return False
        jobs = s['generate_jobs'] + s['grade_jobs'] + s['feature_jobs'] + s.get('smoke_jobs', [])
        if jobs:
            status = subprocess.check_output(['sacct', '-n', '-X', '-j', ','.join(jobs), '--format=JobID%40,State%35', '--parsable2'], text=True)
            allowed_path = HERE / 'RESUME_ALLOWED_FAILURES.json'
            allowed = set(json.loads(allowed_path.read_text())['allowed_task_ids']) if allowed_path.exists() else set()
            for line in status.splitlines():
                if not line.strip():
                    continue
                uid, state = line.split('|')[:2]
                if any(w in state for w in ['FAILED', 'OUT_OF_MEMORY', 'CANCELLED', 'NODE_FAIL', 'TIMEOUT']):
                    assert uid.strip() in allowed, dict(job=uid, state=state)
        if not s.get('smoke_jobs'):
            with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared, fcntl.LOCK_EX)
                if len(queue()) + 3 <= 20:
                    env = os.environ.copy()
                    env['TMPDIR'] = '/tmp'
                    env.pop('DRVT_SMOKE', None)
                    job = subprocess.check_output(['sbatch', '--parsable', '--partition=batch', '--export=ALL', '--array=0,6,12', str(HERE / 'frontier/generate.sbatch')], env=env, text=True).strip().split(';')[0]
                    (HERE / 'SMOKE_ARRAY_IDS.txt').write_text(job + '\n')
                    s['smoke_jobs'] = [job]
                    s['phase'] = 'technical_preflight'
                    atomic(HERE / 'STATE.json', s)
            return False
        rows = read(HERE / 'INPUTS.jsonl')
        done = {f: {json.loads(p.read_text())['id'] for p in (HERE / 'records' / f).glob('*.json') if json.loads(p.read_text()).get('complete')} for f in FAMILIES}
        if s.get('smoke_jobs') and not s.get('smoke_passed'):
            smoke_ids = {r['id'] for r in rows[:8]}
            if not all(smoke_ids <= done[f] for f in FAMILIES):
                s.update(phase='technical_preflight', counts={f: len(v) for f, v in done.items()}, unix=time.time())
                atomic(HERE / 'STATE.json', s)
                return False
            s['smoke_passed'] = True
        q = queue()
        own = os.environ.get('SLURM_ARRAY_JOB_ID', '') + '_' + os.environ.get('SLURM_ARRAY_TASK_ID', '')
        active = {k: v for k, v in q.items() if k != own}
        def running(kind, task):
            return any(j + '_' + str(task) in active for j in s[kind])
        def submit(script, tasks):
            if not tasks:
                return
            with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared, fcntl.LOCK_EX)
                tasks = tasks[:max(0, 20 - len(queue()))]
                if not tasks:
                    return
                env = os.environ.copy()
                env['TMPDIR'] = '/tmp'
                for k in ['RUNTIME', 'HF_HOME', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'TORCH_HOME', 'DRVT_SMOKE']:
                    env.pop(k, None)
                job = subprocess.check_output(['sbatch', '--parsable', '--partition=batch', '--export=ALL', '--array=' + ','.join(map(str, tasks)), str(HERE / 'frontier' / script)], env=env, text=True).strip().split(';')[0]
                kind = {'generate.sbatch': 'generate_jobs', 'grade.sbatch': 'grade_jobs', 'features.sbatch': 'feature_jobs'}[script]
                s[kind].append(job)
                print(json.dumps(dict(submitted=job, script=script, tasks=tasks)), flush=True)
        missing = []
        for i, f in enumerate(FAMILIES):
            for node in range(6):
                task = 6 * i + node
                if not running('generate_jobs', task) and any(r['id'] not in done[f] for k, r in enumerate(rows) if (k % 48) // 8 == node):
                    missing.append(task)
        assert len(s['generate_jobs']) < 100, 'Inspect excessive resumption.'
        submit('generate.sbatch', missing)
        total = sum(map(len, done.values()))
        features = {f: {json.loads(p.read_text())['id'] for p in (HERE / 'features' / f).glob('*.json')} for f in FAMILIES}
        # A feature owner needs only its own immutable completed actor records.
        # Do not leave released GPUs idle while another family is still queued.
        tasks = [6 * i + node for i, f in enumerate(FAMILIES) for node in range(6)
                 if not running('feature_jobs', 6 * i + node)
                 and all(r['id'] in done[f] for k, r in enumerate(rows) if (k % 48) // 8 == node)
                 and any(r['id'] not in features[f] for k, r in enumerate(rows) if (k % 48) // 8 == node)]
        submit('features.sbatch', tasks)
        prepared = HERE / 'teacher/PREPARATION.json'
        needs_prepare = not prepared.exists() or json.loads(prepared.read_text())['groups'] != total
        if total and needs_prepare and time.time() - s.get('last_prepare', 0) > 60:
            subprocess.run([sys.executable, '-B', '-m', 'systems.b324_clean_global_options.primary', 'prepare'], check=True, cwd=ROOT)
            s['last_prepare'] = time.time()
        prep = HERE / 'teacher/PREPARATION.json'
        remaining = []
        if prep.exists():
            remaining = [r for r in read(HERE / 'teacher/primary_inputs.jsonl') if not (HERE / 'teacher/primary' / (r['uid'] + '.json')).exists()]
            tasks = sorted({int(hashlib.sha256(r['id'].encode()).hexdigest(), 16) % 2 for r in remaining})
            assert len(s['grade_jobs']) < 80, 'Inspect excessive grading continuation.'
            submit('grade.sbatch', [t for t in tasks if not running('grade_jobs', t)])
        complete = total == 1104 and prep.exists() and json.loads(prep.read_text())['groups'] == 1104 and not remaining and sum(map(len, features.values())) == 1104
        if complete:
            from systems.b324_clean_global_options.postfit import main as fit
            if not (HERE / 'DEVELOPMENT_RESULTS.json').exists():
                fit()
        s.update(phase='development_complete_requires_review' if complete else 'generation_features_and_offline_grading', counts={f: len(v) for f, v in done.items()}, feature_counts={f: len(v) for f, v in features.items()}, labels_remaining=len(remaining), unix=time.time())
        atomic(HERE / 'STATE.json', s)
        return complete


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--once', action='store_true')
    a = p.parse_args()
    while not step():
        if a.once:
            break
        time.sleep(30)
