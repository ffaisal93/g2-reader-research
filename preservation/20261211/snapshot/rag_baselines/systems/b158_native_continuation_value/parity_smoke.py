"""Diagnose cache/history/backend drift before any development comparison."""
import hashlib,json,os
from pathlib import Path
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b158_native_continuation_value.collect import HERE,SOURCE

def main():
    import torch
    from systems.b138_state_aware_cascade.runner import Reader,DIRECT
    from systems.b151_evidence_value_policy.reader import ValueReader
    from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT
    family=os.environ['FAMILY'];variant=int(os.environ['VARIANT']);model=os.environ['MODEL']
    if variant==3:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    cls=ValueReader if variant==1 else Reader;reader=cls(family,model)
    rows=read(SOURCE/'splits/calibration/generation.jsonl');rows.sort(key=lambda r:hashlib.sha256(('b155-serving-v1'+r['id']).encode()).hexdigest());rows=rows[:2]
    def fingerprint(values):
        h=hashlib.sha256()
        for name,tensor in values:
            x=tensor.detach().reshape(-1);v=torch.cat([x[:16],x[-16:]]).contiguous().view(torch.uint8).cpu().numpy().tobytes()
            h.update(name.encode());h.update(v)
        return h.hexdigest()
    report=dict(family=family,variant=variant,reader_class=cls.__name__,miopen_find=os.environ.get('MIOPEN_FIND_MODE'),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),parameter_sample_sha256=fingerprint(reader.model.named_parameters()),
        initial_buffer_sample_sha256=fingerprint(reader.model.named_buffers()),cases=[],diagnostic_not_a_quality_or_cost_result=True)
    captured={};original=reader.model.generate
    def traced(*args,**kwargs):
        tensors={}
        for k,v in kwargs.items():
            if torch.is_tensor(v):tensors[k]=dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
        captured['inputs']=tensors
        return original(*args,**kwargs)
    reader.model.generate=traced
    dest=HERE/'parity_smoke'/(family+'_variant'+str(variant)+'.json')
    for row in rows:
        stem=hashlib.sha256(row['id'].encode()).hexdigest();old=json.loads((SOURCE/'prefix/calibration'/family/(stem+'.json')).read_text())
        entry=dict(id=row['id'],cached_draft=old['draft'],cached_input_tokens=old['generation']['input_tokens'],scenarios={})
        def call(name):
            visual=family!='q35';system='' if visual else DIRECT;prompt=reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual') if visual else 'Question: '+row['question']
            v,_,_=reader.generate(system,prompt,row['candidate_pages'],512 if visual else 256,False)
            draft=__import__('systems.b104_visdom_reader.run_visdom',fromlist=['extract_sections']).extract_sections(v['answer'])['Answer'] if visual else v['answer']
            entry['scenarios'][name]=dict(draft=draft,raw=v['answer'],input_tensors=captured['inputs'],input_tokens=v['input_tokens'],matches_cache=draft==old['draft'])
        try:
            reader.generate('','Reply OK.',row['candidate_pages'],1,False);call('visual_warmup');call('repeat_visual')
            reader.generate('','Reply OK.',row['candidate_pages'],1,False);reader.generate('','Reply OK.',None,1,False);call('after_text_warmup')
            reset=[]
            for name,module in reader.model.named_modules():
                if hasattr(module,'rope_deltas'):module.rope_deltas=None;reset.append(name)
            entry['reset_rope_modules']=reset;call('after_rope_reset')
        except Exception as error:entry['error']=repr(error)
        report['cases'].append(entry);atomic(dest,report)
        print(json.dumps(dict(family=family,variant=variant,id=row['id'],cache_matches={k:v['matches_cache'] for k,v in entry['scenarios'].items()},error=entry.get('error'))),flush=True)

if __name__=='__main__':main()
