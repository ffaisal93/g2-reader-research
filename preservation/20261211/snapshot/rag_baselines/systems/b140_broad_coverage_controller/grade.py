"""Anonymous paired first/full labels for TRAINING and new calibration only."""
import argparse,concurrent.futures,hashlib,json,re,time
from pathlib import Path
import requests
from systems.b139_shared_prefix_controller.paired_audit import SYSTEM
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b140_broad_coverage_controller'
def prepare(partial=False):
 rows=list(map(json.loads,(EXP/'data/generation.jsonl').read_text().splitlines()));refs={r['question_id']:r for r in map(json.loads,(EXP/'data/diagnostic.jsonl').read_text().splitlines())};jobs={};mapping={}
 for family in ['q3','q35','gemma4_e4b']:
  files=list((EXP/'evaluation'/family/'records').glob('*.json'));assert partial or len(files)==len(rows),(family,len(files));mapping[family]={}
  for r in rows:
   path=EXP/'evaluation'/family/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
   if not path.exists():continue
   v=json.loads(path.read_text());a=v['first_answer'].strip();b=v['full_answer'].strip()
   if a==b:mapping[family][r['id']]={'equal':True};continue
   texts=sorted([a,b]);uid=hashlib.sha256(json.dumps([r['id'],texts],ensure_ascii=False).encode()).hexdigest()
   if int(uid[0],16)%2:texts=texts[::-1]
   jobs[uid]={'id':uid,'question':r['question'],'reference':refs[r['id']]['reference_answer'],'A':texts[0],'B':texts[1]};mapping[family][r['id']]={'equal':False,'key':uid,'first_slot':'A' if a==texts[0] else 'B','full_slot':'A' if b==texts[0] else 'B'}
 base=EXP/'paired';base.mkdir(exist_ok=True);(base/'judgments').mkdir(exist_ok=True)
 def write(name,text):
  p=base/name;t=p.with_suffix('.tmp');t.write_text(text);t.replace(p)
 counts={f:len(mapping[f]) for f in mapping}
 write('requests.jsonl',''.join(json.dumps(jobs[k],ensure_ascii=False)+'\n' for k in sorted(jobs)));write('MAP.json',json.dumps(mapping,indent=2)+'\n');write('MANIFEST.json',json.dumps({'questions':len(rows),'generation_counts':counts,'all_records_complete':all(v==len(rows) for v in counts.values()),'request_ids':sorted(jobs),'unique_pairs':len(jobs),'system':SYSTEM,'reserved_test_questions_used':False},indent=2)+'\n');print('paired_requests',len(jobs),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--partial',action='store_true');p.add_argument('--watch',action='store_true');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');a=p.parse_args()
 if a.prepare:return prepare(a.partial)
 def grade(v):
  dest=EXP/'paired/judgments'/(v['id']+'.json')
  if dest.exists():return
  payload={'model':'Qwen3.5-27B','temperature':0,'max_tokens':192,'chat_template_kwargs':{'enable_thinking':False},'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({k:v[k] for k in ['question','reference','A','B']},ensure_ascii=False)}]}
  for attempt in range(4):
   try:
    res=requests.post(a.endpoint,json=payload,timeout=600);res.raise_for_status();raw=res.json()['choices'][0]['message']['content'];m=re.search(r'\{.*\}',raw,re.S);value=json.loads(m.group(0) if m else raw);assert all(type(value[s][k]) is bool for s in ['A','B'] for k in ['correct','factually_correct','complete'])
    for slot in ['A','B']:
     if not v[slot].strip():value[slot]={k:False for k in ['correct','factually_correct','complete']}
    temp=dest.with_suffix('.tmp');temp.write_text(json.dumps({'judge':value,'raw':raw,'anonymous':True})+'\n');temp.replace(dest);return
   except Exception:
    if attempt==3:raise
    time.sleep(2**attempt)
 start=time.time()
 while True:
  rows=[r for r in map(json.loads,(EXP/'paired/requests.jsonl').read_text().splitlines()) if int(r['id'][:16],16)%a.num_shards==a.shard_index]
  with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
   for n,_ in enumerate(pool.map(grade,rows)):
    if n%20==0:print(json.dumps({'done':n+1,'total':len(rows)}),flush=True)
  manifest=json.loads((EXP/'paired/MANIFEST.json').read_text());required=[k for k in manifest['request_ids'] if int(k[:16],16)%a.num_shards==a.shard_index]
  if not a.watch or (manifest['all_records_complete'] and all((EXP/'paired/judgments'/(k+'.json')).exists() for k in required)):break
  if time.time()-start>570:raise RuntimeError('Teacher wave timed out waiting for complete generation; retain grades and resume missing shard')
  time.sleep(15)
if __name__=='__main__':main()
