"""Source-only retrieval diagnostic on FIT/CAL; never reads confirmation."""
import json,math,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'experiments/b156_native_source_clean_policy'
HERE=ROOT/'experiments/b193_normalized_retrieval_screen'

class NormalizedBM25:
    def __init__(self,chunks):
        self.chunks=chunks;self.postings=defaultdict(list);df=Counter();lengths=[]
        for i,c in enumerate(chunks):
            tokens=self.tokens(c['text']);lengths.append(len(tokens))
            for word,freq in Counter(tokens).items():self.postings[word].append((i,freq));df[word]+=1
        n=len(chunks);raw={w:math.log(n-f+.5)-math.log(f+.5) for w,f in df.items()};mean=sum(raw.values())/len(raw)
        self.idf={w:v if v>=0 else .25*mean for w,v in raw.items()};self.norm=1.5*(.25+.75*np.array(lengths)/np.mean(lengths))
    @staticmethod
    def tokens(text):return re.findall(r'\w+',text.casefold())
    def retrieve(self,question,allowed=None):
        scores=np.zeros(len(self.chunks))
        for word in self.tokens(question):
            for i,freq in self.postings.get(word,[]):scores[i]+=self.idf[word]*freq*2.5/(freq+self.norm[i])
        order=np.argsort(-scores,kind='stable')
        if allowed is not None:order=[i for i in order if self.chunks[int(i)]['document_id'] in allowed]
        return [dict(self.chunks[int(i)],rank=rank,score=float(scores[i])) for rank,i in enumerate(order[:5],1)]

def main():
    results={};complement={}
    for split in ['fit','calibration']:
        chunks=[json.loads(l) for l in (SOURCE/'splits'/split/'corpus/all/chunks.jsonl').open()];rows=[json.loads(l) for l in (SOURCE/'splits'/split/'generation.jsonl').open()]
        index=NormalizedBM25(chunks);counts=Counter();gains=Counter();detail=[]
        for row in rows:
            visual={p['document_id'] for p in row['candidate_pages']}
            candidates=dict(raw_global=row['original_chunks'],normalized_global=index.retrieve(row['question']),raw_scoped=row['policy_chunks'],normalized_scoped=index.retrieve(row['question'],visual))
            # Target IDs are used only to measure coverage here, never retrieve.
            hit={k:any(c['document_id']==row['document_id'] for c in v) for k,v in candidates.items()};counts.update({k:int(v) for k,v in hit.items()})
            gains.update(global_gains=int(hit['normalized_global'] and not hit['raw_global']),global_losses=int(hit['raw_global'] and not hit['normalized_global']),scoped_gains=int(hit['normalized_scoped'] and not hit['raw_scoped']),scoped_losses=int(hit['raw_scoped'] and not hit['normalized_scoped']))
            detail.append(dict(id=row['id'],hits=hit))
        results[split]=dict(questions=len(rows),chunks=len(chunks),target_document_coverage_counts=dict(counts),coverage_gains_losses=dict(gains));HERE.mkdir(exist_ok=True)
        (HERE/(split+'_coverage.json')).write_text(json.dumps(detail,indent=2)+'\n')
        complement[split]=dict(normalized_global_adds_to_raw_scoped=sum(r['hits']['normalized_global'] and not r['hits']['raw_scoped'] for r in detail),raw_global_adds_to_raw_scoped=sum(r['hits']['raw_global'] and not r['hits']['raw_scoped'] for r in detail))
    (HERE/'RESULTS.json').write_text(json.dumps(dict(training_and_calibration_only=True,confirmation_used=False,results=results,not_an_answer_quality_success_claim=True),indent=2)+'\n')
    (HERE/'COMPLEMENTARITY.json').write_text(json.dumps(complement,indent=2)+'\n');print(json.dumps(results))
if __name__=='__main__':main()
