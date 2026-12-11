"""Label the fixed small pilot from actual sources, including extra answer facts."""
import argparse,hashlib,json
from systems.b263_source_checked_recovery.run import ROOT,SOURCE,BANK,SYSTEM
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b265_source_aware_policy_labels'

def prepare():
 requests=[];mapping={}
 for split in ['fit','calibration']:
  source=read(SOURCE/'splits'/split/'generation.jsonl');gold={r['question_id']:r for r in read(SOURCE/'splits'/split/'diagnostic.jsonl')}
  if split=='fit':source=[r for s in ['prose','figure_or_table'] for r in sorted([r for r in source if r['stratum']==s],key=lambda r:hashlib.sha256(('cached-selector-pilot262'+r['id']).encode()).hexdigest())[:64]]
  assert len(source)==128
  for row in source:
   candidates={};name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
   for family in ['q3','q35']:
    state=json.loads((BANK/'states'/split/family/name).read_text())
    for arm,field in [('joint','joint_answer'),('full','reference_answer')]:candidates[family+'::'+arm]=state[field]
   texts=sorted(set(candidates.values()),key=lambda s:hashlib.sha256(s.encode()).hexdigest());anonymous=[dict(id=chr(65+i),text=t) for i,t in enumerate(texts)];r=dict(id=row['id'],split=split,source_group_id=row['source_group_id'],question=row['question'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],reference=gold[row['id']]['reference_answer'],candidates=anonymous);r['uid']=hashlib.sha256(json.dumps([SYSTEM,r],sort_keys=True).encode()).hexdigest();requests.append(r);bytext={v['text']:v['id'] for v in anonymous};mapping[split+'::'+row['id']]=dict(uid=r['uid'],candidates={k:bytext[v] for k,v in candidates.items()})
 write(HERE/'INPUTS.jsonl',requests);atomic(HERE/'MAP.json',mapping);atomic(HERE/'PROTOCOL.json',dict(training_pilot_fit=128,training_validation=128,natural_questions_only=True,teacher_offline_only=True,teacher_inputs='Actual five retrieved bitmaps and same raw source passages; anonymized observed joint/full answers from both backbones; known reference is a check only.',no_new_student_QA_outputs=True,purpose='Audit and improve supervision after two manually verified wrong-row edits passed the reference-only factuality grader.',rubric_identical_to_source_adjudication_control=True,validation_never_updates_student_weights=True,benchmark_evaluation_protocol_unchanged=True,no_full_benchmark_quality_claim=True,source_support_unknown_retained_as_unknown_not_false=True))

def judge(a):
 import systems.b263_source_checked_recovery.run as shared
 shared.HERE=HERE;shared.judge(a)

def report():
 rows=read(HERE/'INPUTS.jsonl');mapping=json.loads((HERE/'MAP.json').read_text());out={}
 old={f:{r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(f+'.jsonl'))} for f in ['q3','q35']}
 for split in ['fit','calibration']:
  for family in ['q3','q35']:
   records=[]
   for r in [r for r in rows if r['split']==split]:
    v=json.loads((HERE/'labels'/(r['uid']+'.json')).read_text());byid={x['id']:x for x in v['teacher'].get('candidates',[])};m=mapping[split+'::'+r['id']];grades={};valid={}
    for arm in ['joint','full']:
     label=byid.get(m['candidates'][family+'::'+arm],{});valid[arm]=bool(v['valid'] and label.get('label_valid'));grades[arm]=[int(label['correct'] and label['complete']),int(label['factually_correct']),int(label['complete'])] if valid[arm] else None
    records.append(dict(id=r['id'],source_group_id=r['source_group_id'],family=family,split=split,source_grades=grades,valid=valid,reference_only_grades=old[family][r['id']]['grades'],source_uid=r['uid']))
   write(HERE/'grades'/split/(family+'.jsonl'),records);out[split+'::'+family]=dict(cases=len(records),paired_source_judgments=sum(all(v['valid'].values()) for v in records),joint_source_judgments=sum(v['valid']['joint'] for v in records),full_source_judgments=sum(v['valid']['full'] for v in records),factual_disagreements=sum(v['valid'][a] and v['source_grades'][a][1]!=v['reference_only_grades'][a][1] for v in records for a in ['joint','full']))
 atomic(HERE/'LABEL_AUDIT.json',dict(cells=out,source_teacher_not_human_gold=True,source_strict_correctness_requires_both_correct_and_complete=True,raw_teacher_objects_preserved=True,benchmark_eval_unchanged=True,no_selector_performance_claim=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();judge(a) if a.phase=='judge' else globals()[a.phase]()
