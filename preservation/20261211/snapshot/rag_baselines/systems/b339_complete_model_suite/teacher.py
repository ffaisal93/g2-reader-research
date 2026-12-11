"""Offline source-aware development labels and unchanged anonymous evaluation."""
import argparse
import concurrent.futures
import json
import os
import time
from systems.b339_complete_model_suite.common import *


def primary_key(row, body):
    from systems.b138_state_aware_cascade.canonical import key
    return key(row['id'], body)


def primary(endpoint, row, reference, body, dest):
    if dest.exists():
        return
    if not body.strip():
        return atomic(dest, dict(judge={k: False for k in KEYS}, deterministic_empty=True))
    from systems.b294_matched_fusion_control.grade import judge_module
    mod = judge_module()
    prompt = 'Candidate type: final_answer\nQuestion: ' + row['question'] + '\nReference answer: ' + reference + '\nCandidate:\n' + body
    expected = hashlib.sha256((mod.SYSTEM + prompt).encode()).hexdigest()
    for experiment in ['b334_bge7', 'b331_matched_baselines', 'b336_qwen35_4b_baselines',
                       'b337_g2_qwen3vl32b', 'b338_g2_author_qwen3vl32b']:
        previous = ROOT / 'experiments' / experiment / 'teacher/primary' / dest.name
        if previous.exists():
            value = json.loads(previous.read_text())
            if value.get('prompt_sha256') == expected and value.get('finish_reason', 'stop') == 'stop' and all(type(value['judge'].get(k)) is bool for k in KEYS):
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(previous, dest)
                return
    payload = mod.post(endpoint, dict(model='Qwen3.5-27B',
        messages=[dict(role='system', content=mod.SYSTEM), dict(role='user', content=prompt)],
        temperature=0, max_tokens=128, chat_template_kwargs=dict(enable_thinking=False),
        response_format=dict(type='json_object')))
    choice = payload['choices'][0]
    raw = choice['message']['content'].strip()
    value = mod.parse_object(raw)
    assert choice['finish_reason'] == 'stop' and all(type(value.get(k)) is bool for k in KEYS)
    atomic(dest, dict(judge=value, finish_reason=choice['finish_reason'], raw=raw,
        prompt_sha256=hashlib.sha256((mod.SYSTEM + prompt).encode()).hexdigest(), usage=payload.get('usage')))


def development(args):
    from systems.b296_actual_expert_training.source_audit import request, module
    m = module()
    fixtures = read(ROOT / 'experiments/b296_actual_expert_training/teacher/SOURCE_PREFLIGHT.jsonl')
    gate = HERE / 'development_teacher' / args.family / ('PREFLIGHT_' + str(args.batch) + '.json')
    if not gate.exists():
        for fixture in fixtures:
            value = request(m, args.endpoint, fixture)
            labels = {c['id']: c for c in value['teacher'].get('candidates', [])}
            assert all(value['annotation_validity'].get(k) and labels.get(k, {}).get('label_valid') is True
                and labels[k]['correct'] is expected and labels[k]['factually_correct'] is expected
                for k, expected in fixture['expected'].items()), 'Source-teacher preflight failed'
        atomic(gate, dict(passed=True, not_training_examples=True))
    gold = {r['question_id']: r for r in read(HERE / 'DEVELOPMENT_GOLD.jsonl')}
    rows = read(HERE / 'DEVELOPMENT_INPUTS.jsonl')[args.batch::args.batches]
    def one(row):
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 120:
            return
        actor = json.loads((HERE / 'dev' / args.family / stem(row)).read_text())
        assert actor['complete']
        for body in sorted(set(actor['answers'].values())):
            primary(args.endpoint, row, gold[row['id']]['reference_answer'], body,
                HERE / 'development_teacher' / args.family / 'primary' / (primary_key(row, body) + '.json'))
        dest = HERE / 'development_teacher' / args.family / 'source' / stem(row)
        if not dest.exists():
            texts = sorted({actor['answers'][a] for a in ['joint', 'text', 'refined', 'fusion'] if actor['answers'][a].strip()},
                key=lambda text: hashlib.sha256(text.encode()).hexdigest())
            req = dict(id=row['id'], question=row['question'], reference=gold[row['id']]['reference_answer'],
                candidate_pages=row['candidate_pages'], policy_chunks=row['policy_chunks'],
                candidates=[dict(id=chr(65+i), text=body) for i, body in enumerate(texts)])
            req['uid'] = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
            label = request(m, args.endpoint, req) if texts else dict(teacher=dict(candidates=[]), annotation_validity={})
            label['answers_by_id'] = {c['id']: c['text'] for c in req['candidates']}
            if texts:
                mirror = dict(req, candidates=[dict(id=chr(65+i), text=body) for i, body in enumerate(reversed(texts))])
                mirror['uid'] = hashlib.sha256(json.dumps(mirror, sort_keys=True).encode()).hexdigest()
                second = request(m, args.endpoint, mirror)
                first_labels = {c['id']: c for c in label['teacher'].get('candidates', [])}
                second_labels = {c['id']: c for c in second['teacher'].get('candidates', [])}
                reverse_ids = {c['text']: c['id'] for c in mirror['candidates']}
                agreed = {}
                for candidate in req['candidates']:
                    first_id, second_id = candidate['id'], reverse_ids[candidate['text']]
                    agreed[first_id] = bool(label['annotation_validity'].get(first_id)
                        and second['annotation_validity'].get(second_id)
                        and first_labels.get(first_id, {}).get('label_valid') is True
                        and second_labels.get(second_id, {}).get('label_valid') is True
                        and all(first_labels[first_id][k] == second_labels[second_id][k] for k in KEYS))
                label['annotation_validity'] = agreed
                label['reversed_presentation'] = second
                label['both_presentations_must_agree'] = True
            atomic(dest, label)
        atomic(HERE / 'development_teacher' / args.family / 'done' / stem(row), dict(id=row['id'], complete=True))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(one, rows))
    assert all((HERE / 'development_teacher' / args.family / 'done' / stem(r)).exists() for r in rows)
    atomic(HERE / 'development_teacher' / args.family / ('COMPLETE_' + str(args.batch) + '.json'), dict(valid=True))


def training_rows(family):
    rows = []
    for row in read(HERE / 'DEVELOPMENT_INPUTS.jsonl'):
        actor = json.loads((HERE / 'dev' / family / stem(row)).read_text())
        label = json.loads((HERE / 'development_teacher' / family / 'source' / stem(row)).read_text())
        byid = {c['id']: c for c in label['teacher'].get('candidates', [])}
        known = {}
        for cid, body in label['answers_by_id'].items():
            if label['annotation_validity'].get(cid) and byid.get(cid, {}).get('label_valid') is True:
                known[body] = [int(byid[cid][k]) for k in KEYS]
        known[''] = [0, 0, 0]
        seen, quality, enabled = set(), {}, {}
        for arm in ['joint', 'text', 'refined', 'fusion']:
            body = actor['answers'][arm]
            quality[arm] = known.get(body, [0, 0, 0])
            enabled[arm] = body in known and body not in seen
            if enabled[arm]:
                seen.add(body)
        rows.append(dict(row, answers=actor['answers'], quality=quality, supervision_enabled=enabled,
            source_annotation_complete=True))
    fit = [r for r in rows if r['split'] == 'fit' and any(r['supervision_enabled'].values())]
    assert len(fit) >= 100, 'Insufficient source-supervised contexts; do not fabricate labels'
    (HERE / 'data').mkdir(exist_ok=True)
    (HERE / 'data' / (family + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in fit))
    atomic(HERE / 'training' / family / 'LABEL_AUDIT.json', dict(eligible_fit=234,
        supervised_contexts=len(fit), unknown_contexts_withheld=234-len(fit),
        invalid_annotations_never_negative_labels=True))
    return rows


def evaluation(args):
    gold = {r['question_id']: r for r in read(ROOT / 'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
    rows = read(HERE / 'INPUTS.jsonl')[args.batch::args.batches]
    def one(row):
        for family in MODELS:
            methods = missing_methods(family)
            record = json.loads((HERE / 'full' / family / stem(row)).read_text())
            assert record['complete'] and set(record['modes']) == set(methods)
            for method in methods:
                body = record['modes'][method]['answer']
                uid = primary_key(row, body)
                primary(args.endpoint, row, gold[row['id']]['reference_answer'], body,
                    HERE / 'teacher/primary' / (uid + '.json'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(one, rows))
    atomic(HERE / 'teacher' / ('COMPLETE_' + str(args.batch) + '.json'), dict(valid=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['development', 'evaluation'])
    p.add_argument('--family')
    p.add_argument('--batch', type=int, default=0)
    p.add_argument('--batches', type=int, default=8)
    p.add_argument('--endpoint', required=True)
    args = p.parse_args()
    (development if args.phase == 'development' else evaluation)(args)
