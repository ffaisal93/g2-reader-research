import os
from systems.b347_visual_text_confirmation.common import *


def main():
    task = json.loads((HERE / 'tasks' / (os.environ['SLURM_ARRAY_TASK_ID'] + '.json')).read_text())
    f = task['family']; count = 1 if task['phase']=='grade' else 8
    env = os.environ.copy()
    env.update(PHASE='score' if task['phase']=='score_helper' else task['phase'], HELPER=str(int(task['phase']=='score_helper')), BASE_FAMILY=f, BATCH=str(task['batch']),
        FAMILY_INDEX=str(BASE_MODELS[f][2]), MODEL_PATH=str(model_path(checker_key(f))), SUITE_TP='1')
    command = ['srun', '--kill-on-bad-exit=1', '--ntasks='+str(count), '--gpus-per-task='+str(8//count), '--cpus-per-task='+str(56//count), '--gpu-bind=closest', 'bash', str(HERE / 'frontier/worker.sh')]
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
