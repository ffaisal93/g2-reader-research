import collections,json,time
from systems.b344_check_refine_candidate_pilot.common import *

def main():
 if (HERE/'MANIFEST.json').exists():return
 rows=read(ROOT/'experiments/b339_complete_model_suite/INPUTS.jsonl');counts={d:13 for d in sorted({r['dataset'] for r in rows})};counts[sorted(counts)[-1]]=12
 chosen=[]
 for dataset,n in counts.items():
  pool=[r for r in rows if r['dataset']==dataset];pool.sort(key=lambda r:hashlib.sha256(('344-outcome-blind-64:'+r['id']).encode()).hexdigest());chosen+=pool[:n]
 assert len(chosen)==len({r['id'] for r in chosen})==64
 (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen))
 smoke=[next(r for r in chosen if r['dataset']==d) for d in sorted(counts)[:4]]
 (HERE/'SMOKE_INPUTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in smoke))
 # Only offline grading reads this file.
 gold={r['question_id']:r for r in read(ROOT/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
 (HERE/'GOLD.jsonl').write_text(''.join(json.dumps(gold[r['id']])+'\n' for r in chosen))
 oldv={r['id']:r for r in read(ROOT/'experiments/b331_matched_baselines/INPUTS.jsonl')}
 for row in chosen:
  assert row['question']==oldv[row['id']]['question']
  assert [(p['id'],p['path']) for p in row['candidate_pages']]==[(p['id'],p['path']) for p in oldv[row['id']]['candidate_pages']]
 for name in ['tasks','banks','full','locks','teacher/primary']:(HERE/name).mkdir(parents=True,exist_ok=True)
 for family in MODELS:
  for name in ['banks','full','locks']:(HERE/name/family).mkdir(parents=True,exist_ok=True)
 configs={}
 for family in MODELS:
  cfg=ROOT/'experiments/b328_compiled_source_policy/frozen'/(family+'.json');configs[family]=dict(path=str(cfg),sha256=sha(cfg),config=json.loads(cfg.read_text()))
 atomic(HERE/'MANIFEST.json',dict(questions=64,models=MODELS,subsets=counts,variants=VARIANTS,input_sha256=sha(HERE/'INPUTS.jsonl'),
  selected_without_outcomes=True,selection='Stratified dataset quota, fixed SHA256 ordering; no references or candidate quality used',
  source_checker='Existing frozen model-specific checker; identical full V+T evidence and threshold across all six variants',
  checker_training=False,configurations=configs,source_evidence_unchanged=True,question_specific_BGE7_and_same_five_images=True,
  single_visual_variants_use_full_source_checker=True,not_a_retrained_visual_only_checker_evaluation=True,
  stage_reuse='Exact existing question/model/prompt/source/role requests only. All imported stage files and requests hashed.',
  timing='Diagnostic reuse: report call counts and generation cost proxies, not fresh online latency.',
  reporting='Report all 64 denominators and paired differences; highlight cases with distinct answers/outcomes. Not a full-benchmark superiority claim.',
  next_step='Train separate source checkers/calibration for promising designs before a larger confirmation evaluation.',
  no_benchmark_references_online=True,global_gpu_job_cap=25,unix=time.time()))
 atomic(HERE/'STATE.json',dict(phase='prepared',submissions=[],unix=time.time()))
 atomic(HERE/'PRIORITY_REQUEST.json',dict(active=True,reserve_gpu_jobs=10,expires_unix=time.time()+7200,reason='User requested fast minimal candidate-architecture diagnostic before full 2271 evaluation'))
 print(json.dumps(dict(questions=64,models=2,variants=6)))
if __name__=='__main__':main()
