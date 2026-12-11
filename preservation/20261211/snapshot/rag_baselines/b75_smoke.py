import hashlib, json, os, re, sys, traceback
from pathlib import Path

ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
OUT=ROOT/'b75_qwen3vl32b_evidence_teacher_v1'
DATA=ROOT/'sft_1000/manifest.jsonl'
OLD='/mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data/sft_1000'
NEW=str(ROOT/'sft_1000')
MODEL='/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B'
PROMPT1='Inspect the question and all five supplied page images in their original order. Extract the precise visible facts needed to answer the question. Identify the relevant page or evidence block and ignore distractors. Do not answer from outside the pages. Return a concise evidence description.'
PROMPT2='Create a grounded natural-language evidence description for a separate answer reasoner. Inspect all five supplied pages, select only evidence relevant to the question, and ignore distractors. Decompose a multi-part or multi-hop question into its smallest necessary subquestions and state the visible evidence for each subquestion separately in prose. Preserve exact entity, row, column, panel, date, unit, and comparison-direction bindings. The supplied reference answer is only a consistency check and is not evidence; never invent or alter page content to match it. If the visible pages do not support the answer, reject the example. For derived questions, stop after stating the source facts and do not perform arithmetic, counting, option selection, or inference. Return only one coherent evidence description of 250 to 350 tokens, with no headings, labels, bullets, or JSON.'

def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def load_data():
 rows=[json.loads(x) for x in DATA.open()]
 by={}
 for x in rows: by.setdefault(x['dataset'],[]).append(x)
 # Deterministically spread picks across each dataset while retaining manifest order.
 selected=[]
 for ds in sorted(by):
  a=by[ds]; selected.extend(a[round(i*(len(a)-1)/4)] for i in range(5))
 return selected

def remap(x):
 paths=[p.replace(OLD,NEW,1) if p.startswith(OLD) else p for p in x['image_paths']]
 return paths

def main():
 import torch
 from transformers import AutoProcessor, AutoModelForImageTextToText
 from PIL import Image
 rank=int(os.environ.get('RANK','0')); world=int(os.environ.get('WORLD_SIZE','1'))
 torch.set_grad_enabled(False)
 if rank==0:
  (OUT/'smoke/records').mkdir(parents=True,exist_ok=True); (OUT/'logs').mkdir(parents=True,exist_ok=True)
 torch.distributed.init_process_group('nccl')
 processor=AutoProcessor.from_pretrained(MODEL,trust_remote_code=True)
 model=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,tp_plan='auto',trust_remote_code=True)
 model.eval()
 rows=load_data()
 # Tensor parallel ranks must process the same prompt in lockstep.
 local=list(enumerate(rows))
 for i,x in local:
  rec={'family_id':x['family_id'],'dataset':x['dataset'],'split':x['split'],'question':x['question'],'image_paths':remap(x),'reference_answer':x['answer'],'prompts':{'pass1':PROMPT1,'pass2':PROMPT2},'prompt_hashes':{'pass1':sha(PROMPT1),'pass2':sha(PROMPT2)},'model':MODEL,'revision':None}
  try:
   paths=rec['image_paths']
   if len(paths)!=5 or any(not Path(p).is_file() for p in paths):
    rec.update(final_evidence_description='reject',rejection_reason='missing_or_wrong_count_images',token_count=None,finish_reason='not_run')
   else:
    images=[Image.open(p).convert('RGB') for p in paths]
    def run(prompt, include_answer=False, blind=''):
     content=[{'type':'text','text':'Question: '+x['question']}]
     content += [{'type':'image','image':im} for im in images]
     if blind: content.append({'type':'text','text':'Pass 1 description: '+blind})
     if include_answer: content.append({'type':'text','text':'Reference answer for consistency verification only; it is not visual evidence: '+x['answer']})
     content.append({'type':'text','text':prompt})
     inp=processor.apply_chat_template([{'role':'user','content':content}],tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
     inp={k:v.to(model.device) if hasattr(v,'to') else v for k,v in inp.items()}
     out=model.generate(**inp,max_new_tokens=1200,do_sample=False)
     new=out[0][inp['input_ids'].shape[-1]:]
     return processor.decode(new,skip_special_tokens=True), int(new.numel()), ('length' if new.numel()>=1200 else 'stop')
    blind,_,_=run(PROMPT1)
    final,n,finish=run(PROMPT2,True,blind)
    tok=processor.tokenizer(final,add_special_tokens=False).input_ids
    reject=final.strip().lower()=='reject' or len(tok)<250 or len(tok)>350 or finish=='length'
    rec.update(blind_description=blind,final_evidence_description='reject' if reject else final,token_count=len(tok),finish_reason=finish,rejection_reason=('teacher_reject_or_length' if reject else None),raw_pass2=final)
   if rank==0: (OUT/f'smoke/records/{i:02d}_{x["dataset"]}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2))
  except Exception as e:
   rec.update(final_evidence_description='reject',rejection_reason='exception: '+repr(e),finish_reason='error')
   if rank==0: (OUT/f'smoke/records/{i:02d}_{x["dataset"]}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2))
 if torch.distributed.is_initialized(): torch.distributed.barrier()
 if rank==0:
  print('DONE_SMOKE_25')
if __name__=='__main__': main()
