"""Continue source-only acquisition without consuming confirmation outcomes."""
import fcntl
import json
import os
import subprocess
import time

from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, sha
from systems.b328_compiled_source_policy.fresh import HERE
from systems.b323_drvt_completion.run import atomic
from systems.b292_trained_source_critic.workflow import queue


def step():
    with (HERE / 'ACQUIRE.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        path = HERE / 'INGESTION_JOBS.json'
        state = json.loads(path.read_text()) if path.exists() else dict(index=[], retrieve=[])
        download = HERE / 'DOWNLOAD_STATUS.json'
        if not (HERE / 'BYTE_SEPARATION.json').exists():
            if download.exists():
                status = json.loads(download.read_text())
                assert not (status.get('completed_pass') and status['downloaded'] < status['expected']), status
            return False
        prepared = HERE / 'ingestion/confirmation/PREPARE.json'
        if not prepared.exists():
            return False
        def submit(script, tasks, dependency=None):
            with (ROOT / 'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared, fcntl.LOCK_EX)
                if len(queue()) + len(tasks) > 20:
                    return None
                command = ['sbatch', '--parsable', '--array=' + ','.join(map(str, tasks))]
                if dependency:
                    command.append('--dependency=afterok:' + dependency)
                command.append(str(POLICY / 'frontier' / script))
                env = os.environ.copy()
                env['TMPDIR'] = '/tmp'
                job = subprocess.check_output(command, env=env, text=True).strip().split(';')[0]
                print(json.dumps(dict(script=script, job=job, tasks=tasks)), flush=True)
                return job
        if not state['index']:
            shards = json.loads(prepared.read_text())['shards']
            assert shards % 8 == 0
            job = submit('index.sbatch', list(range(shards // 8)))
            if job:
                state['index'].append(job)
                atomic(path, state)
        if state['index'] and not state['retrieve']:
            job = submit('retrieve.sbatch', [0], dependency=state['index'][-1])
            if job:
                state['retrieve'].append(job)
        if state['index'] + state['retrieve']:
            status = subprocess.check_output(['sacct', '-n', '-X', '-j', ','.join(state['index'] + state['retrieve']),
                '--format=JobID%40,State%35', '--parsable2'], text=True)
            assert not any(word in status for word in ['FAILED', 'OUT_OF_MEMORY', 'CANCELLED', 'NODE_FAIL', 'TIMEOUT']), status
        complete = (HERE / 'INPUT_PROTOCOL.json').exists()
        state.update(unix=time.time(), phase='source_inputs_ready_no_student_confirmation_yet' if complete else 'source_ingestion',
            source_script_sha256={str(p.relative_to(ROOT)):sha(p) for p in [
                ROOT / 'systems/b328_compiled_source_policy/fresh.py',
                POLICY / 'frontier/index.sbatch', POLICY / 'frontier/retrieve.sbatch']},
            max_expanded_jobs=20)
        atomic(path, state)
        return complete


if __name__ == '__main__':
    while not step():
        time.sleep(20)
