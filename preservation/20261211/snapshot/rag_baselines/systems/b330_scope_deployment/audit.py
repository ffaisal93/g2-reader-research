"""Compare actual HF inputs with vLLM tokenizer/generation inputs, no labels."""
import argparse
import hashlib
import json
import os
import socket
import time
import urllib.request
from pathlib import Path
from systems.b328_compiled_source_policy.policy import ROOT,HERE as POLICY,FAMILIES,sha
from systems.b323_drvt_completion.run import read,atomic

HERE=ROOT/'experiments/b330_scope_deployment'


def prepare():
    HERE.mkdir(parents=True,exist_ok=True)
    for d in ['logs','frontier','alignment','balanced','full','concurrency']:(HERE/d).mkdir(exist_ok=True)
    rows=read(ROOT/'experiments/b322_scope_fullbenchmark/INPUTS.jsonl')
    fixed=json.loads((ROOT/'experiments/b322_scope_fullbenchmark/COST_PANEL.json').read_text())['ids']
    byid={r['id']:r for r in rows};online=['id','dataset','question','candidate_pages','policy_chunks']
    panel=[{k:byid[q][k] for k in online} for q in fixed]
    assert len(panel)==100 and len({r['dataset'] for r in panel})==5
    path=HERE/'BALANCED_INPUTS.jsonl'
    if path.exists():assert read(path)==panel
    else:path.write_text(''.join(json.dumps(r)+'\n' for r in panel))
    chosen=[next(r for r in panel if r['dataset']==d) for d in sorted({r['dataset'] for r in panel})]
    path=HERE/'ALIGNMENT_INPUTS.jsonl'
    if path.exists():assert read(path)==chosen
    else:path.write_text(''.join(json.dumps(r)+'\n' for r in chosen))
    protocol=dict(frozen_scope_c_sha256=sha(POLICY/'FROZEN.json'),balanced_input_sha256=sha(HERE/'BALANCED_INPUTS.jsonl'),
        alignment_inputs_sha256=sha(path),balanced_selection='Original B322 fixed100 cost-panel IDs,20/dataset; no outcome-based selection.',
        alignment='Five fixed questions, one/dataset; native vs vLLM actual input IDs for J/T/structured V/T. Gemma original vs upstream BOS correction.',
        patch_source='https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/gemma4_mm.py',
        no_training_or_threshold_or_prompt_changes=True,expansion_requires_alignment=True,max_jobs=20)
    p=HERE/'PREPARATION.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:atomic(p,protocol)


def post(endpoint,path,payload):
    req=urllib.request.Request(endpoint+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=300) as response:return json.load(response)
    except urllib.error.HTTPError as e:raise RuntimeError(str(e)+': '+e.read().decode()[:2000]) from e


def content(user,pages):
    from systems.b17_qwen3vl_quote_ablation.core import image_data_url
    values=[]
    for p in pages or []:
        values.extend([dict(type='text',text=p['id']+':'),dict(type='image_url',image_url=dict(url=image_data_url(Path(p['path']),1003520)))])
    values.append(dict(type='text',text=user));return values


def fixtures(row):
    from systems.b183_joint_cheap_control.run import BASE,VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT
    text='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks'])
    return [('joint',VISUAL_PRIORITY,text,row['candidate_pages']),('text',BASE,text,None),
        ('fusion_visual','',reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual'),row['candidate_pages']),
        ('fusion_text','',reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['policy_chunks'])),None)]


def find_ids(v):
    if isinstance(v,dict):
        for key in ['prompt_token_ids','token_ids','tokens','input_ids']:
            ids=v.get(key)
            if isinstance(ids,list) and ids and all(isinstance(x,int) for x in ids):return ids
        for value in v.values():
            result=find_ids(value)
            if result is not None:return result
    elif isinstance(v,list):
        for value in v:
            result=find_ids(value)
            if result is not None:return result
    return None


def collect(a):
    import torch
    from systems.b138_state_aware_cascade.runner import Reader
    family=a.family or ['q3','q35','gemma4_e4b','gemma4_e4b'][a.worker]
    patched=a.worker==3 and a.family is None
    output_name=a.output_name or 'worker'+str(a.worker)
    reader=Reader(family,a.model);results=[]
    for row in read(HERE/'ALIGNMENT_INPUTS.jsonl'):
        for fixture_index,(role,system,user,pages) in enumerate(fixtures(row)):
            if a.fixture_shard is not None and fixture_index%4!=a.fixture_shard:continue
            hfcontent=[]
            for p in pages or []:hfcontent.extend([dict(type='text',text=p['id']+':'),dict(type='image')])
            hfcontent.append(dict(type='text',text=user))
            messages=[dict(role='system',content=system),dict(role='user',content=hfcontent)]
            rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs=reader.processor(text=[rendered],images=reader.images(pages) if pages else None,return_tensors='pt')
            expected=inputs['input_ids'][0].tolist();del inputs
            value=reader.generate(system,user,pages,cap=1)[0]
            assert value['input_tokens']==len(expected)
            vmessages=[dict(role='system',content=system),dict(role='user',content=content(user,pages))]
            payload=dict(model='scope-generator',messages=vmessages,chat_template_kwargs=dict(enable_thinking=False))
            tokenized=post(a.endpoint,'/tokenize',dict(payload,add_generation_prompt=True))
            actual=find_ids(tokenized)
            generation=post(a.endpoint,'/v1/chat/completions',dict(payload,temperature=0,max_tokens=1,seed=0,return_token_ids=True))
            generation_ids=generation.get('prompt_token_ids')
            # Prefer the actual engine request IDs where the server exposes them.
            if isinstance(generation_ids,list) and generation_ids:actual=generation_ids
            assert actual is not None,('Tokenizer endpoint did not expose IDs',list(tokenized))
            first=next((i for i,(x,y) in enumerate(zip(expected,actual)) if x!=y),None)
            result=dict(id=row['id'],dataset=row['dataset'],role=role,native_count=len(expected),vllm_count=len(actual),
                generation_prompt_count=generation['usage']['prompt_tokens'],id_equal=expected==actual,
                tokenize_matches_actual_generation_count=len(actual)==generation['usage']['prompt_tokens'],
                native_first16=expected[:16],vllm_first16=actual[:16],native_last16=expected[-16:],vllm_last16=actual[-16:],
                first_difference=first,native_ids=expected,vllm_ids=actual,native_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
                vllm_sha256=hashlib.sha256(json.dumps(actual).encode()).hexdigest(),native_next=value['answer'],
                vllm_next=generation['choices'][0]['message'].get('content'),full_id_source='generation' if generation_ids else 'tokenize')
            results.append(result)
            atomic(HERE/'alignment'/(output_name+'_partial.json'),dict(family=family,results=results,complete=False))
            print(json.dumps(dict(family=family,patched=patched,id=row['id'],role=role,matched=result['id_equal'],delta=len(actual)-len(expected))),flush=True)
    accepted=all(r['id_equal'] and r['tokenize_matches_actual_generation_count'] for r in results)
    atomic(HERE/'alignment'/(output_name+'.json'),dict(family=family,patched=patched,complete=True,accepted=accepted,
        results=results,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),no_reference_or_quality_labels=True))
    if a.family is not None or a.worker!=2:assert accepted,'Input IDs differ; do not launch wider evaluation.'


def merge_q35():
    target=HERE/'alignment/worker1.json'
    if target.exists() and json.loads(target.read_text())['accepted']:return
    values=[json.loads((HERE/'alignment'/('q35_shard'+str(i)+'.json')).read_text()) for i in range(4)]
    assert all(v['accepted'] and len(v['results'])==5 for v in values)
    assert len({v['job'] for v in values})==1
    results=[r for v in values for r in v['results']]
    assert len({(r['id'],r['role']) for r in results})==20
    atomic(target,dict(family='q35',complete=True,accepted=True,results=results,job=values[0]['job'],
        fixture_shards=4,host=values[0]['host'],no_reference_or_quality_labels=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect','merge_q35']);p.add_argument('--worker',type=int);p.add_argument('--model');p.add_argument('--endpoint');p.add_argument('--family');p.add_argument('--output-name');p.add_argument('--fixture-shard',type=int);a=p.parse_args()
    prepare() if a.phase=='prepare' else merge_q35() if a.phase=='merge_q35' else collect(a)
