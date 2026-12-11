import fcntl
import subprocess
import time
import traceback
from systems.b347_visual_text_confirmation.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue


def main():
    from systems.b347_visual_text_confirmation.report import main as report, audit
    definitions = [dict(phase='generate', family=f, batch=0) for f in BASE_MODELS]
    definitions += [dict(phase='score', family=f, batch=b) for f in BASE_MODELS for b in range(BATCHES)]
    definitions += [dict(phase='grade', family='q3', batch=b) for b in range(4)]
    # Extra native workers approach the same locked question assignments from
    # the other end. Each completed answer is still written and graded once.
    definitions += [dict(phase='score_helper', family=f, batch=b) for f in ['q35','q3'] for b in range(BATCHES)]
    for i, t in enumerate(definitions):
        t['id'] = i; atomic(HERE / 'tasks' / (str(i) + '.json'), t)

    def finished(t):
        if t['phase'] == 'generate':
            return generation_ready(t['family'])
        if t['phase'] in ['score','score_helper']:
            return all((folder() / 'full' / t['family'] / stem(r)).exists() for r in rows_for(t['family'], t['batch']))
        return (HERE / 'teacher' / ('COMPLETE_' + str(t['batch']) + '.json')).exists()

    with (HERE / 'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = json.loads((HERE / 'STATE.json').read_text())
            try:
                done = set(state.get('done_ids', [])) | {t['id'] for t in definitions if finished(t)}
                current = queue(); active = {r[0] for r in current}
                running = {i for s in state['submissions'] for i in s['ids'] if s['job'] + '_' + str(i) in active}
                attempts = {i: sum(i in s['ids'] for s in state['submissions']) for i in range(len(definitions))}
                assert not any(attempts[i] >= 8 for i in attempts if i not in done | running), 'Confirmation retry limit'
                generated = all(t['id'] in done for t in definitions if t['phase'] in ['generate', 'score'])
                eligible = [t['id'] for t in definitions if t['id'] not in done | running
                    and not (t['phase']=='score_helper' and t['family']=='q3' and not generation_ready('q3'))]
                priority=dict(generate=0,score_helper=1,score=2,grade=3)
                eligible.sort(key=lambda i:(priority[definitions[i]['phase']],not bool(attempts[i]),i))
                with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
                    fcntl.flock(submit_lock, fcntl.LOCK_EX)
                    current = [r for r in queue() if 'gpu' in r[2].lower()]
                    ids = eligible[:max(0, 25-len(current))]
                    if ids:
                        options = []
                        if not any('extended' in r[3].split(',') for r in current):
                            options = ['--partition=extended']; ids = ids[:1]
                        if all(definitions[i]['phase']=='score_helper' for i in ids):
                            options += ['--time=00:25:00','--time-min=00:15:00']
                        result = subprocess.run(['sbatch', '--parsable', *options, '--array=' + ','.join(map(str, ids)), str(HERE / 'frontier/batch.sbatch')], capture_output=True, text=True)
                        assert result.returncode == 0, result.stderr
                        state['submissions'].append(dict(job=result.stdout.strip().split(';')[0], ids=ids, unix=time.time()))
                state.update(phase='confirming_frozen_visual_text', done_ids=sorted(done), completed_tasks=len(done), total_tasks=len(definitions), unix=time.time())
                atomic(HERE / 'STATE.json', state)
                if time.time() - state.get('last_report_unix', 0) > 120 or len(done) == len(definitions):
                    complete = report(state); state['last_report_unix'] = time.time(); atomic(HERE / 'STATE.json', state)
                    if complete and len(done) == len(definitions):
                        audit(); state['phase']='complete'; atomic(HERE / 'STATE.json', state); report(state); return
            except Exception:
                error = traceback.format_exc(); print(error, flush=True)
                state.update(last_error=error, unix=time.time()); atomic(HERE / 'STATE.json', state)
                if 'retry limit' in error: raise
            time.sleep(20)


if __name__ == '__main__':
    main()
