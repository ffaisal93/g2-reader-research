import fcntl
import subprocess
import time
import traceback
from systems.b346_matched_warm_timing.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue

def dependency_ready(name):
    folder = ROOT / 'experiments' / name
    final = folder / 'FINAL_AUDIT.json'
    if final.exists() and json.loads(final.read_text()).get('complete'):
        return True
    ready = folder / 'GRADING_READY.json'
    return name == 'b345_candidate_checker_retraining' and ready.exists() and json.loads(ready.read_text()).get('all_non_grading_tasks_complete') is True


def main():
    from systems.b346_matched_warm_timing.report import main as report, audit
    # Start the longest independent runs first, including the extended slot.
    order = ['q3vl_32b', 'q35_4b', 'q35', 'gemma4_e4b', 'q3']
    definitions = [dict(id=i, family=f, batch=b) for i, (f, b) in enumerate((f, b) for f in order for b in range(BATCHES))]
    for t in definitions:
        atomic(HERE / 'tasks' / (str(t['id']) + '.json'), t)
    with (HERE / 'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = json.loads((HERE / 'STATE.json').read_text())
            try:
                dependencies = json.loads((HERE / 'MANIFEST.json').read_text())['dependencies']
                if not all(dependency_ready(n) for n in dependencies):
                    state.update(phase='waiting_for_score_experiments', unix=time.time())
                    atomic(HERE / 'STATE.json', state)
                    if time.time() - state.get('last_report_unix', 0) > 120:
                        report(state); state['last_report_unix'] = time.time(); atomic(HERE / 'STATE.json', state)
                    time.sleep(20)
                    continue
                done = {t['id'] for t in definitions if all((HERE / 'full' / t['family'] / stem(r)).exists() for r in assigned(t['family'], t['batch']))}
                current = queue()
                active = {r[0] for r in current}
                running = {i for s in state['submissions'] for i in s['ids'] if s['job'] + '_' + str(i) in active}
                attempts = {i: sum(i in s['ids'] for s in state['submissions']) for i in range(20)}
                assert not any(attempts[i] >= 8 for i in attempts if i not in done | running), 'Timing retry limit'
                candidates = sorted(set(range(20)) - done - running, key=lambda i:(not bool(attempts[i]), i))
                with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
                    fcntl.flock(submit_lock, fcntl.LOCK_EX)
                    current = [r for r in queue() if 'gpu' in r[2].lower()]
                    ids = candidates[:max(0, 25-len(current))]
                    if ids:
                        options = []
                        if not any('extended' in r[3].split(',') for r in current):
                            options = ['--partition=extended']; ids = ids[:1]
                        result = subprocess.run(['sbatch', '--parsable', *options, '--array=' + ','.join(map(str, ids)), str(HERE / 'frontier/batch.sbatch')], capture_output=True, text=True)
                        assert result.returncode == 0, result.stderr
                        state['submissions'].append(dict(job=result.stdout.strip().split(';')[0], ids=ids, unix=time.time()))
                state.update(phase='measuring', completed_tasks=len(done), total_tasks=20, unix=time.time())
                atomic(HERE / 'STATE.json', state)
                if time.time() - state.get('last_report_unix', 0) > 120 or len(done) == 20:
                    complete = report(state); state['last_report_unix'] = time.time(); atomic(HERE / 'STATE.json', state)
                    if complete:
                        audit(); state['phase'] = 'complete'; atomic(HERE / 'STATE.json', state); report(state); return
            except Exception:
                error = traceback.format_exc(); print(error, flush=True)
                state.update(last_error=error, unix=time.time()); atomic(HERE / 'STATE.json', state)
                if 'retry limit' in error: raise
            time.sleep(20)


if __name__ == '__main__':
    main()
