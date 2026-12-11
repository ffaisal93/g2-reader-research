"""Secondary blinded paired consistency audit; never replaces primary labels.

Every changed fixed/controller answer pair is audited, rather than selecting
apparent wins. Exact-equal pairs inherit their identical primary grade.
"""
import argparse,concurrent.futures,hashlib,json,re,time
from pathlib import Path
import requests
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b139_shared_prefix_controller'
SYSTEM='''You are a strict evaluation judge. Grade two final answers independently against the same question and reference. Apply the same criteria to both: correct means semantically correct AND complete; factually_correct means no material false claim; complete means every requested part is answered. An answer that omits a requested item is not correct or complete even if its remaining statements are true. Semantically equivalent answers must receive identical labels, regardless of formatting or length. Do not prefer A or B. Return only JSON with objects A and B, each containing Boolean fields correct, factually_correct, complete. No rationale.'''
def run(endpoint):
 jobs={};maps={}
 for name,base,diag in [('synthetic',EXP,EXP/'data/diagnostic_all.jsonl'),('natural',EXP/'natural_transfer',EXP/'natural_transfer/diagnostic.jsonl')]:
  refs={r['question_id']:r for r in map(json.loads,diag.read_text().splitlines())};maps[name]=[]
  for family in ['q3','q35','gemma4_e4b']:
   for f in (base/'timing'/family).glob('*.json'):
    r=json.loads(f.read_text());a=r['always_reference']['answer'].strip();b=r['cascade']['answer'].strip()
    if a==b:maps[name].append({'id':r['id'],'family':family,'identical':True});continue
    texts=sorted([a,b]);uid=hashlib.sha256(json.dumps([r['id'],texts],ensure_ascii=False).encode()).hexdigest();reverse=int(uid[0],16)%2==1
    if reverse:texts=texts[::-1]
    jobs[uid]={'id':uid,'question':refs[r['id']]['question'],'reference':refs[r['id']]['reference_answer'],'A':texts[0],'B':texts[1]};maps[name].append({'id':r['id'],'family':family,'pair_key':uid,'fixed_slot':'A' if a==texts[0] else 'B','controller_slot':'A' if b==texts[0] else 'B','identical':False})
 out=EXP/'paired_audit';(out/'judgments').mkdir(parents=True,exist_ok=True);(out/'MAP.json').write_text(json.dumps(maps,indent=2)+'\n');(out/'PROTOCOL.json').write_text(json.dumps({'role':'secondary sensitivity analysis; primary scores preserved','selection':'all changed fixed/controller pairs, irrespective of correctness labels','blind':True,'order':'deterministic hash-randomized','training_allowed':False,'requests':len(jobs),'system':SYSTEM},indent=2)+'\n')
 def grade(v):
  dest=out/'judgments'/(v['id']+'.json')
  if dest.exists():return
  payload={'model':'Qwen3.5-27B','temperature':0,'max_tokens':192,'chat_template_kwargs':{'enable_thinking':False},'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({k:v[k] for k in ['question','reference','A','B']},ensure_ascii=False)}]}
  for attempt in range(4):
   try:
    response=requests.post(endpoint,json=payload,timeout=600);response.raise_for_status();raw=response.json()['choices'][0]['message']['content'];match=re.search(r'\{.*\}',raw,re.S);value=json.loads(match.group(0) if match else raw)
    assert all(type(value[s][k]) is bool for s in ['A','B'] for k in ['correct','factually_correct','complete'])
    for s in ['A','B']:
     if not v[s].strip():value[s]={k:False for k in ['correct','factually_correct','complete']}
    temp=dest.with_suffix('.tmp');temp.write_text(json.dumps({'judge':value,'raw':raw,'blind':True},indent=2)+'\n');temp.replace(dest);return
   except Exception:
    if attempt==3:raise
    time.sleep(2**attempt)
 with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
  for n,_ in enumerate(pool.map(grade,jobs.values())):
   if n%20==0:print(json.dumps({'paired_audit_done':n+1,'total':len(jobs)}),flush=True)
 print('Paired consistency audit complete',len(jobs),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');a=p.parse_args();run(a.endpoint)
if __name__=='__main__':main()
