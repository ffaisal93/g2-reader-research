"""Cheap candidate/evidence support features; none is a hard routing rule."""
import re
import numpy as np
STOP=set('a an the and or of to in on for from by with as is are was were be been it its this that these those what which who how according does do did'.split())
def words(s):return set(re.findall(r'\w+',s.lower()))-STOP
def nums(s):return set(re.findall(r'[-+]?\d+(?:[.,]\d+)*%?',s))
def ratio(a,b):return len(a&b)/max(len(a),1)
def jac(a,b):return len(a&b)/max(len(a|b),1)
def polarity(s):
 m=re.search(r'^\s*(?:answer\s*:\s*)?(yes|no)\b',s,re.I);return m.group(1).lower() if m else None
def conflict(a,b):
 def variants(s):
  out={}
  for stem,num in re.findall(r'\b([a-z][a-z_-]*)(\d+(?:\.\d+)?)\b',s.lower()):out.setdefault(stem.replace('-','').replace('_',''),set()).add(num)
  return out
 x,y=variants(a),variants(b);shared=set(x)&set(y);return sum(not bool(x[k]&y[k]) for k in shared)/max(len(shared),1)
def support(question,draft,visual,text):
 from systems.b104_visdom_reader.run_visdom import extract_sections
 d,q=words(draft),words(question);dn=nums(draft);blocks=[];p=polarity(draft)
 for source in [visual,text]:
  w=words(source);a=extract_sections(source)['Answer'];pa=polarity(a) or polarity(source)
  blocks.extend([len(source)/5000,ratio(d,w),jac(d,w),ratio(q,w),ratio(dn,nums(source)),float(bool(re.search(r'not found|insufficient|cannot determine|no relevant',source,re.I))),float(p is not None and pa is not None and p!=pa),float(bool(a.strip()))])
 v,t=words(visual),words(text);ta=extract_sections(text)['Answer']
 blocks.extend([ratio(d,v&t),ratio(d,v|t),jac(v,t),conflict(draft,visual),conflict(draft,text),conflict(draft,question),ratio(nums(question),dn),jac(d,words(ta))])
 assert len(blocks)==24
 return np.asarray(blocks,dtype=float)
def augment(early,question,draft,visual,text):return np.r_[early[:38],support(question,draft,visual,text),early[38:]]
