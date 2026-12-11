"""Regenerate calibration confidence states, preserving exact base answer identities."""
import argparse,hashlib,json
import numpy as np
from systems.b138_state_aware_cascade.runner import ROOT,atomic
from systems.b139_shared_prefix_controller.run import EXP,bm
from systems.b138_state_aware_cascade.canonical import key
from systems.b147_cached_confidence_adapter.train import SOURCE,prompt,HERE,OLD
from systems.b147_cached_confidence_adapter.reader import AdapterProbeReader
from systems.b147_cached_confidence_adapter.prompt import BRIEF

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--prefix',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args()
    rows=[r for r in map(json.loads,SOURCE.read_text().splitlines()) if r['cascade_split']=='calibration'][a.shard_index::a.num_shards]
    modes=['direct','brief'] if a.prefix=='direct' else [a.prefix]
    def path(r,mode):return HERE/'development'/a.family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
    rows=[r for r in rows if any(not path(r,mode).exists() or not path(r,mode).with_suffix('.npz').exists() for mode in modes)]
    if not rows:return
    reference=json.loads((EXP/'frozen/READY.json').read_text())['models'][a.family]['selected'];bm.CHUNKS=EXP/'natural_transfer/corpus';index=bm.BM25('all')
    adapter=HERE/'checkpoints'/a.family/'adapter';assert json.loads((adapter/'TRAINING_RESULT.json').read_text())['success']
    reader=AdapterProbeReader(a.family,a.model,str(adapter));reader.generate('','Reply OK.',cap=1)
    for r in rows:
        for mode in modes:
            dest=path(r,mode)
            if dest.exists() and dest.with_suffix('.npz').exists():continue
            if mode=='brief':system,user,pages,cap,fmt=BRIEF,'Question: '+r['question'],r['candidate_pages'],128,'plain'
            else:system,user,pages,cap,fmt=prompt(r,mode,reference,index)
            value,h,f=reader.candidate(system,user,pages,cap,fmt,reject_at_cap=mode=='brief',abstention_marker='UNCERTAIN' if mode=='brief' else None)
            uid=key(r['id'],value['candidate_answer']);gradepath=OLD/'primary/judgments'/('anonymous__'+uid+'.json');grade=json.loads(gradepath.read_text())['judge'] if gradepath.exists() else None
            dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest.with_suffix('.npz'),hidden=h,features=f)
            old=json.loads((OLD/'development'/a.family/(mode if mode!='brief' else 'direct')/dest.name).read_text())
            atomic(dest,{'id':r['id'],'family':a.family,'prefix':mode,'cascade_split':'calibration','question':r['question'],'answer':value['candidate_answer'],'generation':value,'primary_uid':uid,'primary_grade':grade,'base_answer_matches_stored':value['candidate_answer']==old['answer'],'answer_generation_adapter_disabled':True,'cached_confidence_adapter_enabled':True,'evaluation_records_used':False,'new_speculative_prompt':mode=='brief'})
            print(json.dumps({'family':a.family,'prefix':mode,'id':r['id'],'graded':grade is not None,'base_answer_matches_stored':value['candidate_answer']==old['answer']}),flush=True)
if __name__=='__main__':main()
