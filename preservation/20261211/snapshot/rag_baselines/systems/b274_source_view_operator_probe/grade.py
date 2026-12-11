"""Unchanged anonymous primary labels; source checks for text-only claims."""
import argparse, hashlib, importlib.util, json, os
import concurrent.futures
from types import SimpleNamespace
from systems.b274_source_view_operator_probe.run import HERE, FAMILIES
from systems.b268_dual_verified_cached_solver.data import BANK
from systems.b138_state_aware_cascade.canonical import key
from systems.b156_native_source_clean_policy.native import read, write, atomic
from systems.b263_source_checked_recovery.run import SYSTEM as SOURCE_SYSTEM, content
from systems.b269_teacher_correction_coverage.source_validation import candidate_validity

def prepare():
    rows={r['id']:r for r in read(HERE/'INPUTS.jsonl')};requests={};mapping={}
    for family in FAMILIES:
        for arm in ['joint_visual_priority','joint_neutral','text_neutral']:
            if arm=='joint_visual_priority' and family!='gemma4_e4b':
                candidates=[dict(id=r['id'],generation=dict(answer=r['drafts'][family])) for r in rows.values()]
            else:
                candidates=[json.loads(p.read_text()) for p in (HERE/'records'/family/arm).glob('*.json')];assert len(candidates)==64,(family,arm,len(candidates))
            for value in candidates:
                r=rows[value['id']];text=value['generation']['answer'];uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=r['question'],draft=text,reference=r['reference']);mapping[family+'::'+arm+'::'+r['id']]=uid
    for uid in requests:
        old=BANK/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and not dest.exists():os.link(old,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping)
    source_rows=[];source_map={}
    for qid,r in rows.items():
        texts={family:json.loads((HERE/'records'/family/'text_neutral'/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text())['generation']['answer'] for family in FAMILIES};unique=sorted(set(texts.values()),key=lambda t:hashlib.sha256(t.encode()).hexdigest());candidates=[dict(id=chr(65+i),text=t) for i,t in enumerate(unique)];request=dict(id=qid,question=r['question'],reference=r['reference'],candidate_pages=[],policy_chunks=r['policy_chunks'],candidates=candidates);request['uid']=hashlib.sha256(json.dumps([SOURCE_SYSTEM,request],sort_keys=True).encode()).hexdigest();source_rows.append(request);bytext={v['text']:v['id'] for v in candidates};source_map[qid]=dict(uid=request['uid'],families={f:bytext[t] for f,t in texts.items()})
    write(HERE/'teacher/text_source_inputs.jsonl',source_rows);atomic(HERE/'teacher/TEXT_SOURCE_MAP.json',source_map);atomic(HERE/'teacher/PREPARATION.json',dict(unique=len(requests),fit_only=True,same_primary_rubric=True,text_source_cases=64,text_source_checker_sees_only_the_passages_the_reader_used=True))

def judge(args):
    import systems.b156_native_source_clean_policy.teacher as original
    original.HERE=HERE;original.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=args.shard_index,num_shards=args.num_shards,input_tag='',span_preflight=False))
    spec=importlib.util.spec_from_file_location('source_judge274',HERE.parents[1]/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    def source_one(r):
        dest=HERE/'teacher/text_source'/(r['uid']+'.json')
        if dest.exists():return
        payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SOURCE_SYSTEM),dict(role='user',content=content(r))],temperature=0,max_tokens=768,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=payload['choices'][0];raw=choice['message']['content']
        try:parsed=json.loads(raw)
        except (TypeError,json.JSONDecodeError):parsed={}
        valid=candidate_validity(parsed,choice['finish_reason'],r['candidates'],{c['chunk_id'] for c in r['policy_chunks']});atomic(dest,dict(uid=r['uid'],teacher=parsed,annotation_validity=valid,raw=raw,finish_reason=choice['finish_reason'],teacher_not_human_gold=True))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(source_one,read(HERE/'teacher/text_source_inputs.jsonl')[args.shard_index::args.num_shards]))

def report():
    import numpy as np
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());rows=read(HERE/'INPUTS.jsonl');result={}
    def grade(f,a,q):
        v=json.loads((HERE/'teacher/primary'/(mapping[f+'::'+a+'::'+q]+'.json')).read_text())['judge'];return [int(v[k]) for k in ['correct','factually_correct','complete']]
    for family in FAMILIES:
        arrays={arm:np.asarray([grade(family,arm,r['id']) for r in rows]) for arm in ['joint_visual_priority','joint_neutral','text_neutral']};joint=arrays['joint_visual_priority'];result[family]={}
        for arm,value in arrays.items():
            source=list((HERE/'records'/family/arm).glob('*.json'));generations=[json.loads(p.read_text())['generation'] for p in source]
            result[family][arm]=dict(percent=(100*value.mean(0)).tolist(),repairs_vs_original_joint=((value-joint)>0).sum(0).tolist(),harms_vs_original_joint=((value-joint)<0).sum(0).tolist(),safe_improvements_vs_joint=int(((value>=joint).all(1)&(value>joint).any(1)).sum()),hits512=sum(v['output_tokens']>=512 for v in generations),generated=len(generations))
        stacked=np.stack(list(arrays.values()));best=stacked.sum(2).argmax(0);single=stacked[best,np.arange(len(rows))];result[family]['componentwise_oracle_ceiling_percent']=(100*np.maximum.reduce(list(arrays.values())).mean(0)).tolist();result[family]['single_answer_avg3_oracle_percent']=(100*single.mean(0)).tolist()
        result[family]['strict_unique_text_repairs_over_both_joint_views']=int(((arrays['text_neutral'][:,0]>0)&(joint[:,0]==0)&(arrays['joint_neutral'][:,0]==0)).sum())
    source_map=json.loads((HERE/'teacher/TEXT_SOURCE_MAP.json').read_text())
    for family in FAMILIES:
        source_counts=dict(valid_source_judgments=0,all3_source_supported=0,primary_and_source_all3=0)
        for r in rows:
            source_entry=source_map[r['id']];v=json.loads((HERE/'teacher/text_source'/(source_entry['uid']+'.json')).read_text());cid=source_entry['families'][family];parsed=v['teacher'] if isinstance(v['teacher'],dict) else {};labels=parsed.get('candidates',[]);labels=labels if isinstance(labels,list) else [];label=next((x for x in labels if isinstance(x,dict) and x.get('id')==cid),{});valid=v['annotation_validity'].get(cid) and label.get('label_valid');source_counts['valid_source_judgments']+=bool(valid);good=valid and all(label.get(k) is True for k in ['correct','factually_correct','complete']);source_counts['all3_source_supported']+=bool(good);source_counts['primary_and_source_all3']+=bool(good and all(grade(family,'text_neutral',r['id'])))
        result[family]['text_source_audit']=source_counts
    atomic(HERE/'RESULTS.json',dict(families=result,fit_questions=64,source_teacher_not_human_gold=True,no_routing_performance_or_actual_cost_claim=True,oracle_is_not_a_deployable_selector=True,cohort_conditioned_on_qwen_training_errors=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);args=p.parse_args();judge(args) if args.phase=='judge' else globals()[args.phase]()
