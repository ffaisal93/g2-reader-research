"""Cheap, reference-free signals available before any text-reader call."""
import re
import numpy as np
def words(s):return set(re.findall(r'\w+',s.lower()))
def numbers(s):return set(re.findall(r'[-+]?\d+(?:[.,]\d+)*%?',s))
def pack(uncertainty,hidden,question,draft,chunks):
    h=np.asarray(hidden,dtype=float);h=h/max(np.linalg.norm(h),1e-8)
    q=words(question);d=words(draft);dn=numbers(draft);texts=[c['text'] for c in chunks]
    pools=[words(t) for t in texts];numeric=[numbers(t) for t in texts]
    overlaps=[len(q&w)/max(len(q),1) for w in pools]
    support=[len(dn&n)/max(len(dn),1) for n in numeric]
    scores=[float(c.get('score',0)) for c in chunks]
    joined='\n'.join(texts);allwords=words(joined)
    aux=[len(chunks),len(joined)/15000,len(q),len(d),len(dn),len(d&allwords)/max(len(d),1),len(dn&numbers(joined))/max(len(dn),1),max(overlaps,default=0),np.mean(overlaps) if overlaps else 0,max(support,default=0),np.mean(support) if support else 0,max(scores,default=0),scores[0]-scores[1] if len(scores)>1 else 0]
    assert len(uncertainty)==25
    return np.r_[uncertainty,np.asarray(aux),h]
