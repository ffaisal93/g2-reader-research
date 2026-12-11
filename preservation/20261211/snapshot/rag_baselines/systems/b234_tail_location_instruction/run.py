"""FIT8 task-adherence probe: repeat output instruction after image/question input."""
import argparse,hashlib,json,re,time
from systems.b233_tolerant_location_action.run import ROOT,HERE as OLD,SOURCE,IDS_SYSTEM
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b234_tail_location_instruction'
TAIL='Select the relevant supplied page images. Output only their image IDs separated by commas. Do not answer the original question or add explanations.'
def valid(text):return bool(re.fullmatch(r'(?:image\s*[_#-]?\s*[1-5])(?:\s*[,;\n]\s*image\s*[_#-]?\s*[1-5])*|NONE',text.strip(),re.I))
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args();ids=sorted([json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')],key=lambda q:hashlib.sha256(('tail234-fit8'+q).encode()).hexdigest())[:8];source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
 for q in ids[a.shard_index::a.num_shards]:
  name=hashlib.sha256(q.encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  row=source[q]
  while not (OLD/'records'/a.family/name).exists() or 'ids_only' not in json.loads((OLD/'records'/a.family/name).read_text())['arms']:
   if time.time()>float(__import__('os').environ.get('SLURM_JOB_END_TIME','inf'))-60:return
   time.sleep(1)
  old=json.loads((OLD/'records'/a.family/name).read_text())['arms']['ids_only']['location'];v=reader.generate(IDS_SYSTEM,'Original question: '+row['question']+'\nEvidence request: '+row['question']+'\n\n'+TAIL,row['candidate_pages'],192)[0];atomic(dest,dict(id=q,family=a.family,control=old,tail=v,control_ids_only_format=valid(old['answer']),tail_ids_only_format=valid(v['answer']),system_prompt_images_question_and_cap_unchanged=True,training_only=True,confirmation_used=False,downstream_answers_not_tested_here=True));print(json.dumps(dict(id=q,format_before=valid(old['answer']),format_after=valid(v['answer']))),flush=True)
if __name__=='__main__':main()
