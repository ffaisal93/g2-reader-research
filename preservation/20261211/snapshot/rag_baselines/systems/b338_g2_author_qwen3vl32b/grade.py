"""Same anonymous offline rubric as B330, with exact-prompt label reuse."""
import argparse
import hashlib
import json
import os
from types import SimpleNamespace
from systems.b338_g2_author_qwen3vl32b.worker import ROOT, HERE, METHODS, read, atomic, stem
SOURCE=ROOT/'experiments/b330_scope_deployment'
FAMILIES=['q3vl_32b_author']


def prepare():
    from systems.b294_matched_fusion_control.grade import judge_module
    from systems.b138_state_aware_cascade.canonical import key
    mod = judge_module()
    gold = {r['question_id']: r for r in read(ROOT / 'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
    dest = HERE / 'teacher'
    requests, mapping = {}, {}
    reused = 0
    for family in FAMILIES:
        for row in read(HERE / 'INPUTS.jsonl'):
            record = json.loads((HERE / 'full' / family / stem(row)).read_text())
            assert record['complete'] and set(record['modes']) == set(METHODS)
            g = gold[row['id']]
            for method in METHODS:
                body = record['modes'][method]['answer']
                uid = key(row['id'], body)
                mapping[family + '::' + method + '::' + row['id']] = uid
                requests[uid] = dict(uid=uid, id=row['id'], question=g['question'], reference=g['reference_answer'], draft=body)
                target = dest / 'primary' / (uid + '.json')
                if target.exists():
                    continue
                if not body.strip():
                    atomic(target, dict(uid=uid, judge=dict(correct=False, factually_correct=False, complete=False), deterministic_empty=True))
                    continue
                prompt = 'Candidate type: final_answer\nQuestion: ' + g['question'] + '\nReference answer: ' + g['reference_answer'] + '\nCandidate:\n' + body
                expected = hashlib.sha256((mod.SYSTEM + prompt).encode()).hexdigest()
                for bank in [ROOT / 'experiments/b334_bge7', ROOT / 'experiments/b332_question_pool', ROOT / 'experiments/b331_matched_baselines', SOURCE / 'full', SOURCE / 'balanced', ROOT / 'experiments/b328_compiled_source_policy/benchmark', ROOT / 'experiments/b322_scope_fullbenchmark']:
                    previous = bank / 'teacher/primary' / (uid + '.json')
                    if previous.exists():
                        old = json.loads(previous.read_text())
                        if old.get('prompt_sha256') == expected and old.get('finish_reason', 'stop') == 'stop' and all(isinstance(old['judge'].get(k), bool) for k in ['correct', 'factually_correct', 'complete']):
                            os.link(previous, target)
                            reused += 1
                            break
    assert len(mapping) == 2271 * len(FAMILIES) * len(METHODS)
    (dest / 'primary_inputs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in sorted(requests.values(), key=lambda r: r['uid'])))
    (dest / 'support_inputs.jsonl').write_text('')
    atomic(dest / 'PRIMARY_MAP.json', mapping)
    atomic(dest / 'PREPARATION.json', dict(unique=len(requests), exact_prompt_reuse=reused, anonymous=True, offline_only=True))


def judge(args):
    import systems.b156_native_source_clean_policy.teacher as base
    base.HERE = HERE
    base.judge(SimpleNamespace(endpoint=args.endpoint, shard_index=args.shard_index, num_shards=args.num_shards, input_tag='', span_preflight=False))
    rows = read(HERE / 'teacher/primary_inputs.jsonl')[args.shard_index::args.num_shards]
    for r in rows:
        value = json.loads((HERE / 'teacher/primary' / (r['uid'] + '.json')).read_text())
        assert value.get('finish_reason', 'stop') == 'stop', r['uid']
        assert all(isinstance(value['judge'].get(k), bool) for k in ['correct', 'factually_correct', 'complete'])
    atomic(HERE / 'teacher' / ('COMPLETE_' + str(args.shard_index) + '.json'), dict(shard=args.shard_index, valid=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['prepare', 'judge'])
    p.add_argument('--endpoint', default='http://127.0.0.1:8000/v1/chat/completions')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=25)
    a = p.parse_args()
    prepare() if a.phase == 'prepare' else judge(a)
