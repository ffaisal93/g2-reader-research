import collections,os
from systems.b349_updated_refine_suite.common import *

def main():
 if (HERE/'MANIFEST.json').exists():return
 for n in ['logs','tasks','frontier','source_teacher/requests','teacher/primary','data','training','features','frozen','benchmark_teacher/primary']:(HERE/n).mkdir(parents=True,exist_ok=True)
 source=ROOT/'experiments/b339_complete_model_suite'
 (HERE/'INPUTS.jsonl').write_bytes((source/'INPUTS.jsonl').read_bytes())
 (HERE/'GOLD.jsonl').write_bytes((ROOT/'experiments/b347_visual_text_confirmation/GOLD.jsonl').read_bytes())
 original=ROOT/'experiments/b324_clean_global_options'
 gold={r['question_id']:r for r in read(original/'DIAGNOSTIC.jsonl')}
 (HERE/'DEVELOPMENT_GOLD.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in gold.values()))
 counts={}
 from systems.b138_state_aware_cascade.canonical import key
 for f in MODELS:
  public=(source/'DEVELOPMENT_INPUTS.jsonl') if f in ['q35_4b','q3vl_32b'] else original/'INPUTS.jsonl'
  rows=read(public);assert collections.Counter(r['split'] for r in rows)==dict(fit=234,cal=134)
  (HERE/('DEVELOPMENT_INPUTS_'+f+'.jsonl')).write_bytes(public.read_bytes())
  for n in ['training','features','benchmark','smoke','banks','locks']:(HERE/n/f).mkdir(parents=True,exist_ok=True)
  primary=(source/'development_teacher'/f/'primary') if f in ['q35_4b','q3vl_32b'] else original/'teacher/primary'
  linked=0
  for row in rows:
   a=actor(row,f)
   for body in set(a['answers'].values()):
    if not body.strip():continue
    src=primary/(key(row['id'],body)+'.json');assert src.exists(),str(src)
    dest=HERE/'teacher/primary'/src.name
    if not dest.exists():os.link(src,dest);linked+=1
  counts[f]=linked
  if f in REUSED:
   old=ROOT/'experiments/b345_candidate_checker_retraining'
   (HERE/'frozen'/(f+'.json')).write_bytes((old/'frozen'/(f+'__visual_text_pair.json')).read_bytes())
   for src in (old/'features'/(f+'__visual_text_pair')).iterdir():
    if src.suffix not in ['.npz','.json']:continue
    dest=HERE/'features'/f/src.name
    if not dest.exists():os.link(src,dest)
   atomic(HERE/'frozen'/(f+'_FROZEN.json'),dict(complete=True,reused_unchanged_checker=True,config_sha256=sha(config_path(f))))
 audit=ROOT/'experiments/b322_scope_fullbenchmark/next_sourceview_preparation/PREPARATION.json'
 a=json.loads(audit.read_text());assert not a['fit_CAL_source_overlap'] and not a['benchmark_source_overlap']
 atomic(HERE/'MANIFEST.json',dict(models=MODELS,new_checker_models=NEW,reused_checker_models=REUSED,actions=ACTIONS,
  fit=234,cal=134,benchmark_questions=2271,source_audit_sha256=sha(audit),public_primary_labels_linked=counts,
  checker_recipe='B345 V/T: visual,text,visual-refined,fused source labels; same verification-only LoRA and calibrated heads.',
  generator_frozen=True,refinement_anchor='visual only, never the higher-ranked textual draft',
  direct_caps=dict(visual=256,text=512),standalone_routes_reuse_exact_check_refine_draft_calls=True,
  current_adaptive_retained_immutable=True,benchmark_not_for_tree_or_threshold_fitting=True,
  acceptance='Public CAL gates plus comparison with the frozen original Adaptive-Refine. Report old/new full scores separately per model; do not replace a lower-Avg3 result. Quality ties prefer measured lower warm latency.',
  development_evidence='Original development inputs retained: B324 BM25@5 for the three original models; B339 question-pool BGE@7 for 4B/32B. All benchmark inputs use the same BGE@7/five images.',
  code_draft_in_progress=True,unix=time.time()))
 atomic(HERE/'STATE.json',dict(phase='preparing_updated_suite',submissions=[],unix=time.time()))
 print('Prepared five-model updated suite; reused checkers',REUSED,'new fits',NEW,flush=True)
if __name__=='__main__':main()
