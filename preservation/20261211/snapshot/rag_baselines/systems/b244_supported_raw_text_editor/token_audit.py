"""Fail closed before SFT if any prompt/target would be truncated."""
import argparse,json
from pathlib import Path
from transformers import AutoProcessor
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();processor=AutoProcessor.from_pretrained(a.model,local_files_only=True);rows=[json.loads(line) for line in a.train.open() if line.strip()];lengths=[];completion=[]
for row in rows:
 full=processor.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=False,enable_thinking=False);prompt=processor.apply_chat_template(row['messages'][:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False);n=len(processor.tokenizer.encode(full,add_special_tokens=False));m=len(processor.tokenizer.encode(prompt,add_special_tokens=False));assert n<=8192 and 0<n-m<=512,(row['id'],n,m);lengths.append(n);completion.append(n-m)
a.output.mkdir(parents=True,exist_ok=True);(a.output/'TOKEN_AUDIT.json').write_text(json.dumps(dict(records=len(rows),maximum_context_tokens=max(lengths),maximum_completion_tokens=max(completion),truncated_examples=0,context_cap=8192,output_cap=512))+'\n')
