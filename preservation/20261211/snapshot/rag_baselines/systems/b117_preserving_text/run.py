#!/usr/bin/env python3
"""Controlled supplementary-text pilot using exactly matched B116/B108 traces."""
import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'experiments/b117_preserving_text'
VISUAL = ROOT / 'experiments/b116_simple_preserving_solver/full/q35/records'
TEXT = ROOT / 'experiments/b108_visual_priority_b82_vt_q35_2271/evaluation/records'
BASELINE = ROOT / 'experiments/b116_simple_preserving_solver/full/q35/judgments'
TEXT_RULES = '''Textual evidence is supplementary. Use it to supply requested facts missing from the
visual draft or visual evidence, provided the passage explicitly supports the same entity,
condition, and requested field. For table cells, chart values, labels, and spatial relationships,
prefer precise visual evidence over conflicting textual extraction. Ignore irrelevant text and
text marked not found. Missing textual evidence does not invalidate a visual answer. Preserve
every supported part of the draft. Correct or extend it only when supplied evidence explicitly
justifies the change.'''
SYSTEM = '''You are the final answer editor for document question answering.

You receive the original question, an answer draft, grounded visual evidence, and supplementary
textual evidence. Use the draft as the default. Correct it only when the evidence explicitly
identifies the contradicting entity, value, row, column, or statement. Do not replace a complete
draft with a shorter answer. Answer every requested part and retain necessary entities, values,
units, comparisons, and explanations. For how/why questions, return a complete explanatory
sentence. If the evidence is incomplete, ambiguous, or conflicts without an explicit binding,
preserve the draft.

''' + TEXT_RULES + '''

Do not show analysis and do not use square brackets. Return exactly one line beginning with:
final_answer: <complete answer>'''

QUOTE_SYSTEM = '''Extract only verbatim passages from the supplied retrieved chunks that are
needed to answer the original question and evidence request. Preserve names, dates, numbers,
units, and conditions by copying them exactly. Do not paraphrase, calculate, infer missing facts,
or interpret a chart/table whose row and column bindings are unclear in the extracted text.
Return at most four short passages. Each quote must occur literally within its cited chunk.
Return JSON only: {"supports": [{"rank": 1, "quote": "exact source passage"}]}.
If no relevant passage is available, return {"supports": []}.'''


def verified_passages(raw, chunks):
    """Validate source occurrence, not semantic correctness or question relevance."""
    try:
        obj = json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    except (ValueError, TypeError):
        return [], 1
    by_rank = {str(c['rank']): c for c in chunks}
    supports, rejected = [], 0
    for item in obj.get('supports', [])[:4]:
        if not isinstance(item, dict):
            rejected += 1; continue
        chunk = by_rank.get(str(item.get('rank')))
        quote = item.get('quote', '')
        if not chunk or not isinstance(quote, str) or len(quote.strip()) < 8 or ' '.join(quote.split()) not in ' '.join(chunk['text'].split()):
            rejected += 1; continue
        supports.append({'rank':chunk['rank'], 'document':chunk['document'],
                         'chunk_id':chunk.get('chunk_id', 'chunk-'+str(chunk['rank_in_document'])), 'quote':quote})
    return supports, rejected


def load(directory, key='id'):
    return {r[key]: r for p in directory.glob('*.json') for r in [json.loads(p.read_text())]}


def prepare():
    visual, text = load(VISUAL), load(TEXT)
    excluded = {r['id'] for r in json.loads((ROOT / 'experiments/b116_simple_preserving_solver/diagnostic/q35/MANIFEST.json').read_text())}
    groups = defaultdict(list)
    for qid in sorted(visual):
        v, t = visual[qid], text[qid]
        for a, b in [('question','question'), ('direct_answer_draft','direct_answer_draft'), ('search','search'), ('evidence','visual_evidence')]:
            assert v[a] == t[b], (qid, a)
        if qid not in excluded:
            groups[v['dataset']].append(qid)
    selected = []
    for dataset, ids in sorted(groups.items()):
        ids.sort(key=lambda q: hashlib.sha256(('b117-panel-v1:'+q).encode()).hexdigest())
        selected.extend({'id': qid, 'dataset': dataset} for qid in ids[:40])
    assert len(selected) == 200
    manifest = EXP / 'pilot/MANIFEST.json'
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(selected, indent=2)+'\n')
    wanted = {r['id'] for r in selected}
    diagnostic = []
    for line in (ROOT / 'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open():
        row = json.loads(line)
        qid = row.get('question_id', row.get('id'))
        if qid in wanted:
            row['question_id'] = qid
            diagnostic.append(row)
    assert len(diagnostic) == 200
    (EXP / 'pilot/diagnostic.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in diagnostic))
    (EXP / 'pilot/PROMPT.txt').write_text(SYSTEM+'\n')
    print(json.dumps({'matched_records': len(visual), 'panel': len(selected), 'old_panel_overlap': len(wanted & excluded)}))


def generate(args):
    import requests
    visual, text = load(VISUAL), load(TEXT)
    ids = sorted(r['id'] for r in json.loads((EXP / 'pilot/MANIFEST.json').read_text()))
    ids = [q for i, q in enumerate(ids) if i % args.num_shards == args.shard_index]
    out = EXP / ('pilot/'+args.arm+'/records')
    out.mkdir(parents=True, exist_ok=True)
    for i, qid in enumerate(ids, 1):
        path = out / (hashlib.sha256(qid.encode()).hexdigest()+'.json')
        if path.exists():
            continue
        v, t = visual[qid], text[qid]
        draft = v['direct_answer_draft'] if args.arm == 'direct_text' else v['answer']
        note = t['text_evidence']
        quote_metadata = None
        if args.arm == 'verified_text':
            chunks = t['retrieved_chunks']
            context = '\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'], c['document'], c['rank_in_document'], c['text']) for c in chunks)
            ground_content = 'Original question:\n{}\n\nEvidence request:\n{}\n\nRetrieved chunks:\n{}'.format(v['question'], v['search'], context)
            ground_payload = {'model':'qwen35_2b_base','messages':[{'role':'system','content':QUOTE_SYSTEM},{'role':'user','content':ground_content}], 'temperature':0, 'max_tokens':384,'chat_template_kwargs':{'enable_thinking':False}, 'response_format':{'type':'json_object'}}
            start_ground = time.perf_counter()
            response = requests.post(args.endpoint, json=ground_payload, timeout=600)
            response.raise_for_status()
            ground_result = response.json(); ground_choice = ground_result['choices'][0]
            ground_raw = ground_choice['message']['content']
            supports, rejected = verified_passages(ground_raw, chunks)
            quote_metadata = {'raw':ground_raw,'supports':supports,'rejected_spans':rejected,
                              'latency_seconds':time.perf_counter()-start_ground,'finish_reason':ground_choice.get('finish_reason'),'usage':ground_result.get('usage',{})}
            note = '\n'.join('Rank {}, document {}, {}: {}'.format(s['rank'],s['document'],s['chunk_id'],s['quote']) for s in supports) or 'not found'
            if not supports:
                row = {'id':qid,'dataset':v['dataset'],'question':v['question'],'answer':v['answer'],
                       'baseline_b116_answer':v['answer'],'direct_answer_draft':v['direct_answer_draft'],
                       'input_draft':draft,'visual_evidence':v['evidence'],'text_evidence':note,
                       'solve_response':'BYPASS: no source-validated textual passage','arm':args.arm,
                       'reference_used_by_generation':False,'quote_grounding':quote_metadata,
                       'generation':{'finish_reason':'bypass','usage':{},'latency_seconds':0}}
                tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)
                print(json.dumps({'arm':args.arm,'done':i,'total':len(ids),'id':qid,'bypass':True}),flush=True)
                continue
        if re.search(r'evidence:\s*(?:\[\s*)?not found', note, re.I):
            note = 'not found'
        content = 'Original question:\n{}\n\nAnswer draft:\n{}\n\nGrounded visual evidence:\n{}\n\nSupplementary textual evidence:\n{}'.format(v['question'], draft, v['evidence'], note)
        payload = {'model': 'qwen35_2b_base', 'messages': [{'role':'system','content':SYSTEM}, {'role':'user','content':content}], 'temperature':0, 'max_tokens':192, 'chat_template_kwargs':{'enable_thinking':False}}
        for attempt in range(5):
            try:
                start = time.perf_counter()
                response = requests.post(args.endpoint, json=payload, timeout=600)
                response.raise_for_status()
                result = response.json()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        choice = result['choices'][0]
        raw = choice['message']['content'].strip()
        found = re.search(r'final_answer\s*:\s*(.*)', raw, re.I | re.S)
        answer = found.group(1).strip() if found else raw
        if answer.startswith('[') and answer.endswith(']'):
            answer = answer[1:-1].strip()
        row = {'id': qid, 'dataset': v['dataset'], 'question': v['question'], 'answer': answer,
               'baseline_b116_answer': v['answer'], 'direct_answer_draft':v['direct_answer_draft'],
               'input_draft': draft, 'visual_evidence': v['evidence'], 'text_evidence': note,
               'solve_response':raw, 'arm':args.arm, 'reference_used_by_generation':False,
               'prompt_sha256':hashlib.sha256((SYSTEM+content).encode()).hexdigest(),
               'generation':{'finish_reason':choice.get('finish_reason'), 'usage':result.get('usage',{}), 'latency_seconds':time.perf_counter()-start}}
        if quote_metadata is not None:
            row['quote_grounding'] = quote_metadata
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)
        print(json.dumps({'arm':args.arm,'done':i,'total':len(ids),'id':qid}), flush=True)


def report():
    baseline = load(BASELINE, 'question_id')
    ids = [r['id'] for r in json.loads((EXP / 'pilot/MANIFEST.json').read_text())]
    output = {'panel_n':len(ids), 'selection':'40 per dataset by fixed question-ID hash, excluding B116 development panel; no outcomes used for selection', 'arms':{}}
    for arm in ['b116', 'direct_text', 'b116_text', 'verified_text']:
        if arm == 'verified_text' and not (EXP / 'pilot/verified_text/judgments').exists():
            continue
        values = baseline if arm == 'b116' else load(EXP / ('pilot/'+arm+'/judgments'), 'question_id')
        assert all(q in values for q in ids), (arm, len(values))
        summary = {}
        for metric in ['correct','factually_correct','complete']:
            count = sum(values[q]['judge'][metric] for q in ids)
            repairs = sum(values[q]['judge'][metric] and not baseline[q]['judge'][metric] for q in ids)
            harms = sum(baseline[q]['judge'][metric] and not values[q]['judge'][metric] for q in ids)
            summary[metric] = {'count':count,'percent':100*count/len(ids),'repairs':repairs,'harms':harms,'net':repairs-harms}
        summary['by_dataset'] = {}
        for dataset in sorted({baseline[q]['dataset'] for q in ids}):
            members = [q for q in ids if baseline[q]['dataset']==dataset]
            summary['by_dataset'][dataset] = {metric:sum(values[q]['judge'][metric] for q in members) for metric in ['correct','factually_correct','complete']}
        if arm != 'b116':
            records = load(EXP / ('pilot/'+arm+'/records'))
            summary['changed_answers'] = sum(records[q]['answer']!=records[q]['baseline_b116_answer'] for q in ids)
        output['arms'][arm] = summary
    (EXP/'pilot/RESULTS.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare','generate','report'])
    p.add_argument('--arm', choices=['direct_text','b116_text','verified_text'])
    p.add_argument('--endpoint'); p.add_argument('--shard-index',type=int,default=0); p.add_argument('--num-shards',type=int,default=4)
    args = p.parse_args()
    if args.action == 'prepare': prepare()
    elif args.action == 'report': report()
    else: generate(args)


if __name__ == '__main__': main()
