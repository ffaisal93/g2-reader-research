"""Allocate all eight GPUs with the appropriate generator/checker split."""
import json
import os
import socket
import sys
from systems.b339_complete_model_suite.common import *


def main():
    task = json.loads((HERE / 'tasks' / (os.environ['SLURM_ARRAY_TASK_ID'] + '.json')).read_text())
    phase, family = task['phase'], task.get('family', 'q3')
    tp = MODELS[family]['tp']
    if phase in ['development_teacher', 'evaluation_teacher']:
        workers, gpus = 1, 8
    else:
        gpus = 2*tp if phase in ['full', 'full_smoke'] else tp
        if phase == 'embed':
            gpus = 1
        workers = 8//gpus
    environment = os.environ.copy()
    environment.update(SUITE_PHASE=phase, SUITE_FAMILY=family, SUITE_WORKERS=str(workers),
        SUITE_BATCH=str(task.get('batch', 0)), SUITE_BATCHES=str(task.get('batches', 1)),
        SUITE_TP=str(tp), SUITE_GPUS_PER_WORKER=str(gpus),
        FAMILY_INDEX=str(MODELS[family]['index']), MODEL_PATH=str(model_path(family)),
        SUITE_TASK_ID=os.environ['SLURM_ARRAY_TASK_ID'])
    if phase == 'train':
        environment.update(MASTER_ADDR=socket.gethostname(), MASTER_PORT=str(50000+int(os.environ['SLURM_JOB_ID'])%10000))
    else:
        environment.pop('MASTER_ADDR', None)
        environment.pop('MASTER_PORT', None)
    command = ['srun', '--kill-on-bad-exit=1', '--ntasks='+str(workers), '--gpus-per-task='+str(gpus),
        '--cpus-per-task='+str(56//workers), '--gpu-bind=closest',
        'bash', str(HERE / 'frontier/worker.sh')]
    os.execvpe(command[0], command, environment)


if __name__ == '__main__':
    main()
