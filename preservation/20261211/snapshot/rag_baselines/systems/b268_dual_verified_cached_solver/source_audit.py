"""Audit frozen selected edits; never fit weights or readjust the threshold."""
import argparse, hashlib, json
from systems.b268_dual_verified_cached_solver.data import HERE, ROOT
from systems.b263_source_checked_recovery.run import SYSTEM, SOURCE
from systems.b156_native_source_clean_policy.native import read, write, atomic

AUDIT = HERE / 'source_audit'

def prepare():
    results = json.loads((HERE / 'POLICY_RESULTS.json').read_text())
    gold = {r['question_id']: r['reference_answer'] for r in read(SOURCE / 'splits/calibration/diagnostic.jsonl')}
    requests, mapping = [], {}
    for family in ['q3', 'q35']:
        selected = results['selected'][family]
        profile = selected.get('development_check')
        if not profile or not profile['eligible_for_source_and_serving_check']:
            continue
        mode = selected['mode']
        frozen = json.loads((HERE / 'frozen' / family / 'selected.json').read_text())
        data = {r['id']: r for r in read(HERE / 'data' / (family + '.jsonl'))}
        for qid in frozen['selected_changed_check_ids']:
            row = data[qid]
            generated = json.loads((HERE / 'calibration' / family / mode / (hashlib.sha256(qid.encode()).hexdigest() + '.json')).read_text())
            assert generated['probability_B'] > frozen['threshold']
            texts = sorted({row['draft'], generated['edit_answer']}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
            assert len(texts) == 2
            candidates = [dict(id=chr(65+i), text=t) for i, t in enumerate(texts)]
            request = dict(id=qid, family=family, question=row['question'], source_group_id=row['source_group_id'], candidate_pages=row['candidate_pages'], policy_chunks=row['policy_chunks'], reference=gold[qid], candidates=candidates)
            request['uid'] = hashlib.sha256(json.dumps([SYSTEM, request], sort_keys=True).encode()).hexdigest()
            requests.append(request)
            bytext = {v['text']: v['id'] for v in candidates}
            mapping[family + '::' + qid] = dict(uid=request['uid'], draft=bytext[row['draft']], edit=bytext[generated['edit_answer']])
    write(AUDIT / 'INPUTS.jsonl', requests)
    atomic(AUDIT / 'MAP.json', mapping)
    atomic(AUDIT / 'PROTOCOL.json', dict(cases=len(requests), selected_changes_only=True, selection_frozen_before_audit=True, source_teacher_not_human_gold=True, reference_and_source_metrics_distinct=True, no_threshold_readjustment=True, no_weight_updates=True, no_benchmark_evaluation_record_used=True))

def judge(args):
    import systems.b263_source_checked_recovery.run as shared
    shared.HERE = AUDIT
    shared.judge(args)

def report():
    mapping = json.loads((AUDIT / 'MAP.json').read_text())
    rows = []
    for key, m in mapping.items():
        value = json.loads((AUDIT / 'labels' / (m['uid'] + '.json')).read_text())
        byid = {r['id']: r for r in value['teacher'].get('candidates', [])}
        grades, valid = {}, {}
        for arm in ['draft', 'edit']:
            label = byid.get(m[arm], {})
            valid[arm] = bool(value['valid'] and label.get('label_valid'))
            grades[arm] = [int(label['correct'] and label['complete']), int(label['factually_correct']), int(label['complete'])] if valid[arm] else None
        rows.append(dict(key=key, uid=m['uid'], valid=valid, source_grades=grades))
    write(AUDIT / 'GRADES.jsonl', rows)
    summary = {}
    for family in ['q3', 'q35']:
        selected = [r for r in rows if r['key'].startswith(family + '::')]
        paired = [r for r in selected if all(r['valid'].values())]
        summary[family] = dict(selected_changes=len(selected), paired_valid=len(paired), unknown=len(selected)-len(paired), repairs=[sum(r['source_grades']['edit'][i] > r['source_grades']['draft'][i] for r in paired) for i in range(3)], harms=[sum(r['source_grades']['edit'][i] < r['source_grades']['draft'][i] for r in paired) for i in range(3)])
    atomic(AUDIT / 'RESULTS.json', dict(families=summary, source_teacher_not_human_gold=True, source_checks_do_not_replace_primary_metrics=True, no_policy_changes_from_this_audit=True, no_success_claim=True))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['prepare', 'judge', 'report'])
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    args = p.parse_args()
    judge(args) if args.phase == 'judge' else globals()[args.phase]()
