import argparse,concurrent.futures,hashlib,json,time
from systems.b152_repair_coverage.prepare import HERE
from systems.b138_state_aware_cascade.runner import atomic
from systems.b104_visdom_reader.run_visdom import request
SYSTEM='''Create two realistic minimally wrong drafts for training a document-QA computation controller. You see a question, a verified correct answer, and actual evidence notes. Return JSON only: {"variants":[{"type":"...","draft":"..."},{"type":"...","draft":"..."}]}. Change only one important fact or omit one required answer part per variant; preserve natural style, most wording, and comparable length. Use different errors: a number/unit/entity/condition binding mistake or omitted comparison/list item. The error must be correctable from the provided notes. Do not insert labels like wrong, uncertain, corrupted, variant, or training. Do not invent extra evidence. Do not output the correct answer or explanations. If fewer than two such errors are supported, return fewer variants.'''
def main():
 p=argparse.ArgumentParser();p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');a=p.parse_args();rows=list(map(json.loads,(HERE/'parents.jsonl').read_text().splitlines()))
 def run(r):
  uid=r['family']+'_'+hashlib.sha256(r['id'].encode()).hexdigest();dest=HERE/'teacher'/f'{uid}.json'
  if dest.exists():return
  content=SYSTEM+'\nQuestion:\n'+r['question']+'\nVerified answer:\n'+r['verified_answer']+'\nVisual note:\n'+r['visual']+'\nText note:\n'+r['text']
  raw,meta=request(a.endpoint,'Qwen3.5-27B',content,768)
  try:
   start=raw.index('{');obj=json.JSONDecoder().raw_decode(raw[start:])[0];variants=obj['variants'];assert isinstance(variants,list) and len(variants)<=2
   variants=[v for v in variants if isinstance(v,dict) and isinstance(v.get('draft'),str) and v['draft'].strip() and v['draft'].strip()!=r['verified_answer'].strip()]
   atomic(dest,{'id':r['id'],'family':r['family'],'source_group_id':r['source_group_id'],'variants':variants,'raw':raw,'generation':meta,'training_only':True});print(json.dumps({'family':r['family'],'id':r['id'],'variants':len(variants)}),flush=True)
  except (ValueError,KeyError,AssertionError,TypeError) as e:
   atomic(HERE/'teacher_invalid'/f'{uid}.json',{'raw':raw,'error':str(e),'id':r['id'],'family':r['family']});raise
 with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(run,rows))
if __name__=='__main__':main()
