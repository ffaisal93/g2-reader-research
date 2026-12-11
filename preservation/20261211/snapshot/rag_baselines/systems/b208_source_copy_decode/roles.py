"""Real cached-role parity/cost screen including multimodal reading stages."""
import argparse,functools,hashlib,json,time
from pathlib import Path
from systems.b208_source_copy_decode.actual import assisted
from systems.b208_source_copy_decode.replay import index
from systems.b208_source_copy_decode.micro import ROOT,SOURCE,HERE,read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args();reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
 bank=ROOT/'experiments/b194_joint_reuse_value';source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')};manifest={r['document']:r for r in read(SOURCE/'splits/calibration/pdf_manifest.jsonl')};rows=[json.loads(p.read_text()) for p in (bank/'states/calibration'/a.family).glob('*.json')];rows=sorted(rows,key=lambda r:hashlib.sha256(('actual-copy208'+r['id']).encode()).hexdigest())[:4];fit=[json.loads(p.read_text()) for p in sorted((bank/'states/fit'/a.family).glob('*.json'))];tok=reader.processor.tokenizer
 static={role:index([tok.encode(r['stages'][role]['answer'],add_special_tokens=False) for r in fit],8) for role in ['locate','ground']}
 for row in rows[a.shard_index::4]:
  dest=HERE/'role_actual_v2'/a.family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json');result=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,roles={});r=source[row['id']];q=r['question'];pages=r['candidate_pages'];texts={}
  for page in pages:
   d=page['document_id'];ocr=json.loads((SOURCE/'extraction'/d/(manifest[d]['pdf_sha256']+'.json')).read_text())['pages'];texts[page['id']]=ocr[page['page_index']]
  for role in ['locate','ground']:
   if role in result['roles']:continue
   selected=pages if role=='locate' else [p for p in pages if p['id'] in row['selected_pages']]
   user='Original question: '+q+'\nEvidence request: '+row['stages']['search']['answer'] if role=='locate' else 'Question: '+q
   tick=time.perf_counter();runtime=index([tok.encode(t,add_special_tokens=False) for t in [q,*[texts[p['id']] for p in selected]]],8);proposal_preparation_seconds=time.perf_counter()-tick
   original=reader.model.generate;values={};stats={}
   for phase in ['warmup','measured']:
    for method in (['normal','copy','singleton'] if a.shard_index%2==0 else ['singleton','copy','normal']):
     current={}
     reader.copy_singleton=method=='singleton'
     if method!='normal':reader.model.generate=functools.partial(assisted,reader,original,runtime,static[role],current)
     try:v=reader.generate(PROMPTS[role],user,selected,cap=192 if role=='locate' else 320)[0]
     finally:reader.model.generate=original
     if phase=='measured':values[method]=v;stats[method]=current
   result['roles'][role]=dict(values=values,stats=stats,proposal_preparation_seconds=proposal_preparation_seconds,checks=dict(exact_answer_parity=values['normal']['answer']==values['copy']['answer'],cached_reference_parity=values['normal']['answer']==row['stages'][role]['answer'],singleton_parity=values['normal']['answer']==values['singleton']['answer']))
   atomic(dest,result);print(json.dumps(dict(family=a.family,id=row['id'],role=role,checks=result['roles'][role]['checks'])),flush=True)
if __name__=='__main__':main()
