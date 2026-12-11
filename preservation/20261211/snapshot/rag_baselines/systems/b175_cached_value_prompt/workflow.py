"""Complete smoke checks, one FIT epoch, and development scoring; no test use."""
import json, time
from systems.b175_cached_value_prompt.train import HERE
from systems.b159_native_refinement_value.workflow import queue, submit
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own
from systems.b156_native_source_clean_policy.native import atomic

FAMILIES = ['q3', 'q35', 'gemma4_e4b']


def main():
    import fcntl
    guard = (HERE / 'coordinator.lock').open('a'); fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        state = json.loads((HERE / 'JOBS.json').read_text()); q = queue(); progress = {}
        for index, family in enumerate(FAMILIES):
            smoke = HERE / 'smoke' / family / 'STATE.json'
            ready = smoke.exists() and json.loads(smoke.read_text()).get('score_records') == 16
            folder = HERE / 'training' / family
            n = len(list((folder / 'scores').glob('*.json')))
            done = n == 128
            progress[family] = dict(smoke_pass=ready, calibration_scores=n, expected_scores=128)
            if done or not ready: continue
            parents = state.setdefault('training', {}).setdefault(family, [])
            active = any(any(v[0].startswith(j + '_') or v[0] == j for j in parents) for v in q)
            if not active:
                if parents:
                    last = run(['sacct', '-n', '-X', '-j', parents[-1], '--format=State', '--parsable2'])
                    assert not any(s in last for s in ['FAILED', 'OUT_OF_MEMORY']), (family, last)
                job = submit(str(HERE / 'frontier/train.sbatch'), [index])
                if job: parents.append(job); atomic(HERE / 'JOBS.json', state)
        atomic(HERE / 'STATE.json', dict(phase='FIT_cached_prompt_training_and_calibration_scoring', models=progress,
            confirmation_used=False, quality_cost_success_demonstrated=False))
        if all(v['calibration_scores'] == 128 for v in progress.values()):
            from systems.b175_cached_value_prompt.calibrate import main as calibrate
            calibrate(); return
        jobs = [state['smoke']] + [j for values in state.get('training', {}).values() for j in values]
        route_own(jobs)
        # Surface smoke failures instead of consuming more nodes blindly.
        if not any(v[0].startswith(state['smoke'] + '_') for v in queue()):
            assert all(v['smoke_pass'] for v in progress.values()), 'Smoke incomplete; inspect before continuing.'
        time.sleep(20)


if __name__ == '__main__': main()
