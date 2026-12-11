"""Anonymous training/CAL primary labels for actual strong-option answers."""
import argparse
import hashlib
import json
import os
import time
from systems.b324_clean_global_options.run import HERE, FAMILIES, read, atomic, ROOT
OLD = ROOT / 'experiments/b286_representative_training_actors'
from systems.b138_state_aware_cascade.canonical import key


def prepare():
    from systems.b294_matched_fusion_control.grade import judge_module
    mod = judge_module()
    gold = {r['question_id']: r for r in read(HERE / 'DIAGNOSTIC.jsonl')}
    requests, mapping = {}, {}
    groups = 0
    for f in FAMILIES:
        for p in (HERE / 'records' / f).glob('*.json'):
            v = json.loads(p.read_text())
            if not v.get('complete'):
                continue
            groups += 1
            g = gold[v['id']]
            for arm, text in v['answers'].items():
                uid = key(v['id'], text)
                requests[uid] = dict(uid=uid, id=v['id'], question=g['question'], reference=g['reference_answer'], draft=text)
                mapping[f + '::' + arm + '::' + v['id']] = uid
                target = HERE / 'teacher/primary' / (uid + '.json')
                if target.exists():
                    continue
                if not text.strip():
                    atomic(target, dict(uid=uid, judge=dict(correct=False, factually_correct=False, complete=False), deterministic_empty=True))
                    continue
                prompt = 'Candidate type: final_answer\nQuestion: ' + g['question'] + '\nReference answer: ' + g['reference_answer'] + '\nCandidate:\n' + text
                expected = hashlib.sha256((mod.SYSTEM + prompt).encode()).hexdigest()
                for bank in ['b286_representative_training_actors', 'b298_expanded_source_calibration', 'b296_actual_expert_training']:
                    old = ROOT / 'experiments' / bank / 'teacher/primary' / (uid + '.json')
                    if old.exists() and json.loads(old.read_text()).get('prompt_sha256') == expected:
                        os.link(old, target)
                        break
    def write(path, rows):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(path)
    write(HERE / 'teacher/primary_inputs.jsonl', sorted(requests.values(), key=lambda r: r['uid']))
    write(HERE / 'teacher/support_inputs.jsonl', [])
    atomic(HERE / 'teacher/PRIMARY_MAP.json', mapping)
    atomic(HERE / 'teacher/PREPARATION.json', dict(groups=groups, unique=len(requests), anonymous=True, clean_TRAIN_and_CAL_only=True, no_benchmark_primary_reuse=True))


def live(a):
    import systems.b296_actual_expert_training.primary as base
    base.HERE = HERE
    actual_end = float(os.environ.get('SLURM_JOB_END_TIME', 'inf'))
    while time.time() < actual_end - 240:
        original_deadline = os.environ.get('SLURM_JOB_END_TIME')
        os.environ['SLURM_JOB_END_TIME'] = str(actual_end - 165)
        try:
            base.judge(a)
        finally:
            if original_deadline is None:
                os.environ.pop('SLURM_JOB_END_TIME', None)
            else:
                os.environ['SLURM_JOB_END_TIME'] = original_deadline
        prep = json.loads((HERE / 'teacher/PREPARATION.json').read_text())
        rows = [r for r in read(HERE / 'teacher/primary_inputs.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(), 16) % a.num_shards == a.shard_index]
        if prep['groups'] == 1104 and all((HERE / 'teacher/primary' / (r['uid'] + '.json')).exists() for r in rows):
            return
        time.sleep(10)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['prepare', 'live'])
    p.add_argument('--endpoint', default='http://127.0.0.1:8000/v1/chat/completions')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=2)
    a = p.parse_args()
    prepare() if a.phase == 'prepare' else live(a)
