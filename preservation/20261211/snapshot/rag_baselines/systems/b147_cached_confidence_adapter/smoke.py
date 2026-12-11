"""Reload confidence-only adapter; verify base answer identity and cached application."""
import argparse,hashlib,json
from systems.b138_state_aware_cascade.runner import atomic,DIRECT
from systems.b147_cached_confidence_adapter.train import HERE,SOURCE
from systems.b147_cached_confidence_adapter.reader import AdapterProbeReader

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args()
    rows=[r for r in map(json.loads,SOURCE.read_text().splitlines()) if r['cascade_split']=='fit'];row=sorted(rows,key=lambda r:hashlib.sha256(('b147-serving-smoke'+r['id']).encode()).hexdigest())[a.index]
    adapter=HERE/'checkpoints'/a.family/'smoke';reader=AdapterProbeReader(a.family,a.model,str(adapter))
    first=reader.generate(DIRECT,'Question: '+row['question'],row['candidate_pages'],64)[0]
    candidate,h,f=reader.candidate(DIRECT,'Question: '+row['question'],row['candidate_pages'],64)
    assert first['answer']==candidate['answer'],'Answer generation changed under candidate wrapper'
    assert candidate['probe_prefill_tokens']>0 and candidate['probe_decoder_steps']==1 and not candidate['probe_vision_inputs']
    assert all(module.disable_adapters for module in reader.confidence_adapter.modules() if hasattr(module,'disable_adapters')),'LoRA left enabled after confidence call'
    atomic(HERE/'serving_smoke'/a.family/(str(a.index)+'.json'),{'success':True,'family':a.family,'id':row['id'],'scope':'two-step diagnostic adapter reload, not evaluated performance','base_answer_unchanged':True,'adapter_disabled_after_check':True,'candidate':candidate,'hidden_dimensions':h.shape[0],'confidence_A_given_AB':float(f[0]),'AB_mass':float(f[1])})
    print(json.dumps({'family':a.family,'index':a.index,'success':True,'cached_probe_seconds':candidate['probe_gpu_seconds']}),flush=True)
if __name__=='__main__':main()
