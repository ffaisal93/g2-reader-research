import os
from systems.b346_matched_warm_timing.common import *


def main():
    t = json.loads((HERE / 'tasks' / (os.environ['SLURM_ARRAY_TASK_ID'] + '.json')).read_text())
    family = t['family']; tp = MODELS[family]['tp']; count = workers(family)
    env = os.environ.copy()
    env.update(SUITE_FAMILY=family, SUITE_TP=str(tp), SUITE_BATCH=str(t['batch']),
        FAMILY_INDEX=str(MODELS[family]['index']), MODEL_PATH=str(model_path(family)))
    command = ['srun', '--kill-on-bad-exit=1', '--ntasks=' + str(count), '--gpus-per-task=' + str(2*tp), '--cpus-per-task=' + str(56//count), '--gpu-bind=closest', 'bash', str(HERE / 'frontier/worker.sh')]
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
