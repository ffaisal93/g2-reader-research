"""Resumable source-state extraction, at most20 expanded user allocations."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

from systems.b326_faithful_prefix_controller.features import HERE, SOURCE, ROOT, FAMILIES
from systems.b323_drvt_completion.run import read, atomic
from systems.b292_trained_source_critic.workflow import queue


def step():
    with (HERE / 'WORKFLOW.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        state = json.loads((HERE / 'STATE.json').read_text())
        if state['jobs']:
            status = subprocess.check_output(['sacct', '-n', '-X', '-j', ','.join(state['jobs']),
                '--format=JobID%40,State%35', '--parsable2'], text=True)
            assert not any(s in status for s in ['FAILED', 'OUT_OF_MEMORY', 'CANCELLED', 'NODE_FAIL', 'TIMEOUT']), status
        rows = read(SOURCE / 'INPUTS.jsonl')
        done = {f: {json.loads(p.read_text())['id'] for p in (HERE / 'features' / f).glob('*.json')} for f in FAMILIES}
        active = queue()
        missing = [6 * i + node for i, f in enumerate(FAMILIES) for node in range(6)
            if not any(j + '_' + str(6 * i + node) in active for j in state['jobs'])
            and any(r['id'] not in done[f] for k, r in enumerate(rows) if (k % 48) // 8 == node)]
        if missing:
            with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared, fcntl.LOCK_EX)
                missing = missing[:max(0, 20 - len(queue()))]
                if missing:
                    env = os.environ.copy()
                    env['TMPDIR'] = '/tmp'
                    for key in ['RUNTIME', 'HF_HOME', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'TORCH_HOME']:
                        env.pop(key, None)
                    job = subprocess.check_output(['sbatch', '--parsable', '--export=ALL', '--array=' + ','.join(map(str, missing)),
                        str(HERE / 'frontier/features.sbatch')], env=env, text=True).strip().split(';')[0]
                    state['jobs'].append(job)
                    print(json.dumps(dict(job=job, tasks=missing)), flush=True)
        complete = all(len(done[f]) == 368 for f in FAMILIES)
        if complete and not (HERE / 'DEVELOPMENT_RESULTS.json').exists():
            from systems.b326_faithful_prefix_controller.postfit import main
            main()
        state.update(unix=time.time(), counts={f: len(done[f]) for f in FAMILIES},
                     phase='development_complete_requires_review' if complete else 'source_feature_collection')
        atomic(HERE / 'STATE.json', state)
        return complete


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    while not step():
        if args.once:
            break
        time.sleep(30)
