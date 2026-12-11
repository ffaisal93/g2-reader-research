"""Anonymous unchanged three-flag offline rubric for frozen confirmation."""
import argparse
import json
import os
import time

from systems.b328_compiled_source_policy.fresh import HERE
from systems.b323_drvt_completion.run import read


def prepare():
    import systems.b324_clean_global_options.primary as base
    base.HERE = HERE
    base.prepare()


def live(a):
    import systems.b296_actual_expert_training.primary as base
    base.HERE = HERE
    actual_end = float(os.environ.get('SLURM_JOB_END_TIME','inf'))
    while time.time() < actual_end - 240:
        original = os.environ.get('SLURM_JOB_END_TIME')
        os.environ['SLURM_JOB_END_TIME'] = str(actual_end - 165)
        try:
            base.judge(a)
        finally:
            if original is None:
                os.environ.pop('SLURM_JOB_END_TIME',None)
            else:
                os.environ['SLURM_JOB_END_TIME'] = original
        prepared = json.loads((HERE/'teacher/PREPARATION.json').read_text())
        rows = read(HERE/'teacher/primary_inputs.jsonl')
        if prepared['groups']==144 and all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in rows):
            return
        time.sleep(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','live'])
    parser.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions')
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--num-shards',type=int,default=1)
    a=parser.parse_args()
    prepare() if a.phase=='prepare' else live(a)
