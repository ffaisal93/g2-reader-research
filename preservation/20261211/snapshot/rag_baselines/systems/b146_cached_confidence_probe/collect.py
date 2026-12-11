"""Training-only direct/text drafts with a cached, quoted-answer confidence step."""
import argparse, hashlib, json
import numpy as np
from systems.b139_shared_prefix_controller.run import ROOT, EXP, bm, context, atomic, DIRECT, reader_prompt, GENERIC_QA_PROMPT
from systems.b136_text_only_rag.run import SYSTEM as TEXT
from systems.b146_cached_confidence_probe.reader import ProbeReader
HERE=ROOT/'experiments/b146_cached_confidence_probe'

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=24);p.add_argument('--functional',action='store_true');a=p.parse_args()
    source=ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl'
    rows=list(map(json.loads,source.read_text().splitlines()))
    if a.functional:
        rows=[r for r in rows if r['cascade_split']=='calibration']
        rows=sorted(rows,key=lambda r:hashlib.sha256(('quoted-probe-functional'+r['id']).encode()).hexdigest())[a.shard_index:a.shard_index+1]
    else:rows=rows[a.shard_index::a.num_shards]
    modes=['direct','text','reference_prefix'] if not a.functional else [('direct' if a.shard_index%2==0 else 'text')]
    def missing(r):
        stem=hashlib.sha256(r['id'].encode()).hexdigest()
        return any(not (HERE/('quoted_smoke' if a.functional else 'development')/a.family/mode/(stem+'.json')).exists() or not (HERE/('quoted_smoke' if a.functional else 'development')/a.family/mode/(stem+'.npz')).exists() for mode in modes)
    rows=[r for r in rows if missing(r)]
    if not rows:return
    reference=json.loads((EXP/'frozen/READY.json').read_text())['models'][a.family]['selected']
    bm.CHUNKS=EXP/'natural_transfer/corpus';index=bm.BM25('all');reader=ProbeReader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    for r in rows:
        chunks=index.retrieve(r['question'])
        for mode in modes:
            path=HERE/('quoted_smoke' if a.functional else 'development')/a.family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
            if path.exists() and path.with_suffix('.npz').exists():continue
            system=DIRECT if mode=='direct' else TEXT
            user='Question: '+r['question']+('' if mode=='direct' else '\n\nRetrieved text chunks:\n'+context(chunks))
            pages=r['candidate_pages'] if mode=='direct' else None;cap=512;candidate_format='plain'
            if mode=='reference_prefix':
                pages=r['candidate_pages']
                if reference['prefix']=='visual':system='';user=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual');candidate_format='sections'
                else:system=DIRECT;user='Question: '+r['question'];cap=256
            value,h,f=reader.candidate(system,user,pages,cap,candidate_format)
            assert h.ndim==1 and np.isfinite(h).all() and np.isfinite(f).all()
            path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),hidden=h,features=f)
            atomic(path,{'id':r['id'],'family':a.family,'prefix':mode,'cascade_split':r['cascade_split'],'source_group_id':r['source_group_id'],'question':r['question'],'answer':value['candidate_answer'],'generation':value,'source_chunks':chunks,'reference_used_by_generation':False,'weights_updated':False})
            print(json.dumps({'family':a.family,'prefix':mode,'id':r['id'],'done':True,'cached_probe_seconds':value['probe_gpu_seconds']}),flush=True)
if __name__=='__main__':main()
