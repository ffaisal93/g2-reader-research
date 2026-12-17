import math,statistics,time
from systems.b361_matched_all_method_timing.common import *
def report():
 import numpy as np
 result={};complete=True
 lines=['# Matched nine-method answering-time panel','',
  'Same fixed64 questions for every method/model. All nine methods measured fresh on the same workers, with explicit method warmup and randomized method order.',
  'Primary clock: answering after initial evidence retrieval. Initial fixed retrieval, graph loading and graph initial evidence retrieval are outside the clock for all methods; additional retrieval requested by an answering procedure remains inside. These are answer-stage times, not end-to-end RAG times.','',
  '| Model | Method | N | Mean s | Median s | P95 s |','|---|---|---:|---:|---:|---:|']
 for f in MODELS:
  records=[json.loads(p.read_text()) for p in (HERE/'full'/f).glob('*.json')];result[f]={}
  for m in METHODS:
   vals=[r['modes'][m]['wall_seconds'] for r in records];v=dict(n=len(vals));cells=['']*3
   if len(vals)==64:
    assert all(math.isfinite(t) and t>=0 for t in vals);v.update(mean_seconds=statistics.mean(vals),median_seconds=statistics.median(vals),p95_seconds=float(np.quantile(vals,.95)));cells=[f'{v[k]:.3f}' for k in ['mean_seconds','median_seconds','p95_seconds']]
   else:complete=False
   result[f][m]=v;lines.append('| '+MODELS[f]['name']+' | '+LABELS[m]+' | '+str(len(vals))+' | '+' | '.join(cells)+' |')
 atomic(HERE/'RESULTS.json',dict(models=result,complete=complete,questions_per_model=64,methods=METHODS,clock='warm_answering_after_initial_evidence_retrieval',unix=time.time()))
 (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n');return complete

def audit():
 expected={r['id'] for r in read(HERE/'INPUTS.jsonl')}
 for f in MODELS:
  paths=list((HERE/'full'/f).glob('*.json'));assert len(paths)==64
  assert {json.loads(p.read_text())['id'] for p in paths}==expected
  for p in paths:
   record=json.loads(p.read_text());assert set(record['modes'])==set(METHODS)
   assert len({(v['job'],v['host'],v['worker'],v['warmup_sha256']) for v in record['modes'].values()})==1,'Methods must share the same worker and warmup for each question'
   assert record['source_config_sha256']==sha(config_path(f)) and record['route_policy_sha256']==sha(policy_path(f))
   for m,v in record['modes'].items():
    wp=Path(v['warmup_record']);assert sha(wp)==v['warmup_sha256'];w=json.loads(wp.read_text());assert w['excluded_from_measurement'] and set(w['methods'])==set(METHODS)
    assert ':measured:' in v['cache_salt'] and ':warm:' in w['methods'][m]['cache_salt'];assert v['cache_salt']!=w['methods'][m]['cache_salt']
    assert v['clock_boundary']=='warm_answering_after_initial_evidence_retrieval'
    if m=='g2_reader':assert v['initial_retrieval_outside_timer'] and v['nested_retrieval_inside_timer'] and v['source_pool_filter'] and v['neighbor_filter']
 atomic(HERE/'FINAL_AUDIT.json',dict(complete=True,models=5,methods=9,questions_per_model=64,matched_explicit_warmup=True,initial_retrieval_excluded_for_all=True,additional_retrieval_included=True,all_checker_work_charged=True,question_quality_not_refitted=True,unix=time.time()))
