"""BGE-base-en-v1.5 normalized CLS retrieval, mandatory question document pools."""
import json
from pathlib import Path
import numpy as np
from systems.b332_question_pool.retrieval import canonical
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/b334_bge7'
CHUNKS=ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval'
MODEL=ROOT.parent/'models/bge-base-en-v1.5'
INSTRUCTION='Represent this sentence for searching relevant passages: '


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel,AutoTokenizer
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        self.model=AutoModel.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32).eval().to('cuda:0')

    def encode(self,texts,query=False,batch_size=48):
        torch=self.torch;parts=[]
        for start in range(0,len(texts),batch_size):
            batch=texts[start:start+batch_size]
            if query:batch=[INSTRUCTION+t for t in batch]
            inputs=self.tokenizer(batch,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                vectors=self.model(**inputs,return_dict=True).last_hidden_state[:,0]
                vectors=torch.nn.functional.normalize(vectors,p=2,dim=1)
            parts.append(vectors.float().cpu().numpy())
        return np.concatenate(parts) if parts else np.empty((0,768),dtype=np.float32)


def select(chunks,vectors,query,allowed,top_k=7):
    allowed=set(allowed)
    indices=np.asarray([i for i,c in enumerate(chunks) if canonical(c['document']) in allowed],dtype=np.int64)
    assert len(indices)>=top_k,'Insufficient allowed chunks'
    scores=vectors[indices] @ query
    chosen=np.argsort(-scores,kind='stable')[:top_k]
    return [dict(rank=rank,score=float(scores[i]),**chunks[int(indices[i])]) for rank,i in enumerate(chosen,1)]


class Corpus:
    encoder=None
    def __init__(self,dataset):
        self.chunks=[json.loads(l) for l in (CHUNKS/dataset/'chunks.jsonl').open()]
        self.vectors=np.load(HERE/'embeddings'/(dataset+'.npy'),mmap_mode='r')
        assert len(self.chunks)==len(self.vectors)
        if Corpus.encoder is None:Corpus.encoder=Encoder()

    def for_pool(self,documents):
        corpus=self
        class Bound:
            def retrieve(self,query):
                return select(corpus.chunks,corpus.vectors,Corpus.encoder.encode([query],query=True)[0],documents)
        return Bound()
