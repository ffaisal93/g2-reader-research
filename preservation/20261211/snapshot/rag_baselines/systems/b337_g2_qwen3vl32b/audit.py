"""Deterministic completeness, source-pool and graph checks after full grading."""
import hashlib,json,time
import numpy as np
from systems.b337_g2_qwen3vl32b.workflow import ROOT,HERE,FAMILY,read,atomic,qstem,dstem

def main():
 documents=read(HERE/'DOCUMENTS.jsonl');rows=read(HERE/'INPUTS.jsonl');assert len(documents)==1277 and len(rows)==2271
 nodes=0;failures=0
 for row in documents:
  v=json.loads((HERE/'graphs'/FAMILY/dstem(row)).read_text());emb=np.asarray(v['embeddings']);n=len(v['nodes'])
  assert v['family']==FAMILY and v['dataset']==row['dataset'] and v['document']==row['document']
  assert v['source_only'] and not v['query_or_reference_used'] and v['evolution_iterations']==3
  assert emb.shape==(n,768) and np.isfinite(emb).all()
  assert all(all(isinstance(link,int) and 0<=link<n for link in node['links']) for node in v['nodes'])
  nodes+=n;failures+=v['model_format_failure_count']
 counts={};caps={};fmt=0
 for row in rows:
  r=json.loads((HERE/'full'/FAMILY/qstem(row)).read_text());v=r['modes']['g2_reader']
  assert r['complete'] and r['family']==FAMILY and v['allowed_documents']==row['allowed_documents'] and v['no_online_reference_or_teacher']
  assert all(x['nodes']<=5 for x in v['retrievals']);fmt+=bool(v['model_format_failure'])
  for t in v['trace']:
   role={1000:'Planner',2048:'Reasoner',216:'Checker'}.get(t['max_tokens'],'Other')
   counts[role]=counts.get(role,0)+1;caps[role]=caps.get(role,0)+(t['finish_reason']=='length')
 atomic(HERE/'GRAPH_AUDIT.json',dict(complete=True,documents=len(documents),nodes=nodes,model_format_failures=failures,own_model_source_only_graphs=True,all_links_valid=True,embeddings_finite=True,unix=time.time()))
 atomic(HERE/'DIAGNOSTICS.json',dict(n=len(rows),format_failures=fmt,stages={r:dict(calls=n,at_length=caps[r],percent_length=100*caps[r]/n) for r,n in counts.items()},deterministic_saved_trace_counts=True,no_model_judgments_for_diagnostics=True,unix=time.time()))
 atomic(HERE/'FINAL_AUDIT.json',dict(complete=True,questions=2271,graphs=1277,model='Qwen3-VL-32B-Instruct',reference_free_online=True,graph_pool_source_checked=True,code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'systems/b337_g2_qwen3vl32b').glob('*.py')},unix=time.time()))
if __name__=='__main__':main()
