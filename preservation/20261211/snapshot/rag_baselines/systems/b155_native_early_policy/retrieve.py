"""ColQwen2 top5 with strictly split-local native source pools."""
import argparse,concurrent.futures,json,sys
from pathlib import Path
import torch
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b155_native_early_policy'
sys.path.insert(0,str(ROOT/'systems/b102_full_visdombench'))
from colqwen_runtime import load_retriever,encode_queries
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--adapter',required=True);p.add_argument('--split',required=True,choices=['fit','calibration','confirmation']);a=p.parse_args();folder=HERE/'splits'/a.split;rows=list(map(json.loads,(folder/'retrieval_inputs.jsonl').read_text().splitlines()));manifest=list(map(json.loads,(folder/'pdf_manifest.jsonl').read_text().splitlines()));allowed_docs={r['document'] for r in manifest};paths=sorted(p for p in (HERE/'embeddings').glob('all/*/page_*.pt') if p.parent.name in allowed_docs);assert len(paths)==sum(r['pages'] for r in manifest),(len(paths),sum(r['pages'] for r in manifest));passages=[torch.load(p,map_location='cpu',weights_only=True) for p in paths];replicas=[load_retriever(a.base,a.adapter,'cuda:'+str(i)) for i in range(8)];out=folder/'retrieval/records';out.mkdir(parents=True,exist_ok=True)
    def worker(i):
        model,processor=replicas[i];device='cuda:'+str(i)
        for r in rows[i::8]:
            dest=out/(r['question_id']+'.json')
            if dest.exists():continue
            allowed=set(r['candidate_documents']);candidates=[n for n,p in enumerate(paths) if p.parent.name in allowed];assert candidates
            with torch.cuda.device(device),torch.inference_mode():
                query=encode_queries(model,processor,[r['question']]);scores=processor.score_multi_vector(query,[passages[n] for n in candidates],device=device)[0].float().cpu()
            hits=[]
            for rank,idx in enumerate(torch.argsort(scores,descending=True)[:5].tolist(),1):
                path=paths[candidates[idx]];image=HERE/'assets'/path.relative_to(HERE/'embeddings').with_suffix('.png');hits.append({'rank':rank,'document':path.parent.name,'page':int(path.stem.split('_')[-1]),'score':float(scores[idx]),'image_path':str(image)})
            value={**r,'retrieval':hits,'image_paths':[v['image_path'] for v in hits],'retriever':'vidore/colqwen2-v0.1','top_k':5};tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False)+'\n');tmp.replace(dest);print(json.dumps({'question_id':r['question_id'],'done':True}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(worker,range(8)))
if __name__=='__main__':main()
