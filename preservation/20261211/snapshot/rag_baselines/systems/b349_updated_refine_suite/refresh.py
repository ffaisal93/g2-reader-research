"""Reuse exact, rubric-matched cached labels and refresh the pending comparison."""
import argparse,fcntl,os
from systems.b349_updated_refine_suite.common import *
from systems.b339_complete_model_suite.teacher import primary_key
from systems.b294_matched_fusion_control.grade import judge_module

def main():
 system=judge_module().SYSTEM
 gold={r['question_id']:r['reference_answer'] for r in read(HERE/'GOLD.jsonl')}
 sources=['b347_visual_text_confirmation','b348_selected_draft_refinement','b339_complete_model_suite','b345_candidate_checker_retraining','b344_check_refine_candidate_pilot','b334_bge7','b331_matched_baselines','b336_qwen35_4b_baselines','b337_g2_qwen3vl32b','b338_g2_author_qwen3vl32b']
 cache_names={source:{p.name for p in (ROOT/'experiments'/source/'teacher/primary').glob('*.json')} for source in sources}
 added=0
 for f in MODELS:
  for row in benchmark_rows():
   path=HERE/'benchmark'/f/stem(row)
   if not path.exists():continue
   r=json.loads(path.read_text())
   bodies={v['answer'] for v in r['modes'].values()}|set(r['modes']['check_refine']['drafts'].values())
   for body in bodies:
    name=primary_key(row,body)+'.json';dest=HERE/'benchmark_teacher/primary'/name
    if dest.exists():continue
    prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+gold[row['id']]+'\nCandidate:\n'+body
    expected=hashlib.sha256((system+prompt).encode()).hexdigest()
    with (HERE/'benchmark_teacher'/('label_'+name+'.lock')).open('a') as lock:
     try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
     if dest.exists():continue
     if not body.strip():atomic(dest,dict(judge={k:False for k in KEYS},deterministic_empty=True));added+=1;continue
     for source in sources:
      if name not in cache_names[source]:continue
      cached=ROOT/'experiments'/source/'teacher/primary'/name
      if not cached.exists():continue
      value=json.loads(cached.read_text())
      if value.get('prompt_sha256')==expected and value.get('finish_reason','stop')=='stop' and all(type(value.get('judge',{}).get(k)) is bool for k in KEYS):
       os.link(cached,dest);added+=1;break
 from systems.b349_updated_refine_suite.report import main as report
 report();print(json.dumps(dict(unix=time.time(),cached_labels_added=added)),flush=True)

if __name__=='__main__':main()
