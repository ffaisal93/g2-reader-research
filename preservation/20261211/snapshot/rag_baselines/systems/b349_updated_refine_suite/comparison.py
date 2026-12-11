"""One provenance-preserving old/new table; blank cells stay ungraded/unrun."""
import csv
from systems.b349_updated_refine_suite.common import *


def main():
 old=json.loads((ROOT/'experiments/b339_complete_model_suite/RESULTS.json').read_text())['models']
 oldtime=json.loads((ROOT/'experiments/b346_matched_warm_timing/RESULTS.json').read_text())['models']
 path=HERE/'RESULTS.json';new=json.loads(path.read_text()) if path.exists() else dict(models={},timing={})
 jointpath=ROOT/'experiments/b355_joint_draft_baseline/RESULTS.json'
 joint=json.loads(jointpath.read_text()).get('models',{}) if jointpath.exists() else {}
 gemmapath=ROOT/'experiments/b354_gemma_original_plus_visual/RESULTS.json'
 gemmathree=json.loads(gemmapath.read_text()).get('methods',{}).get('three_draft_check_refine',{}) if gemmapath.exists() else {}
 gemmaadaptivepath=ROOT/'experiments/b356_gemma_three_adaptive/RESULTS.json'
 gemmaadaptive=json.loads(gemmaadaptivepath.read_text()) if gemmaadaptivepath.exists() else {}
 graph={};ingestion={}
 for value in json.loads((ROOT/'experiments/b341_global_model_suite/RESULTS.json').read_text()).values():
  if value.get('complete'):
   graph.update(value['results']['models'])
   ingestion.update({f:value['results']['ingestion'] for f in value['results']['models']})
 g24b=ROOT/'experiments/b358_global_qwen35_4b'
 if (g24b/'FINAL_AUDIT.json').exists():
  value=json.loads((g24b/'RESULTS.json').read_text())
  if value.get('all_quality_graded'):
   graph['q35_4b']=value['models']['q35'];ingestion['q35_4b']=value['ingestion']
 methods=[('visual_rag','Visual RAG (256)'),('text_rag','Textual RAG baseline (256)'),('joint_draft_baseline','Joint draft: Q+images+text (512)'),('visdom','Modality fusion'),
  ('dr_v','DR-V'),('dr_vt','DR-VT'),('g2_global','G²-Reader: shared Content Graph'),
  ('old_check_refine','Previous Check-and-Refine (joint+text)'),('new_check_refine','Updated Check-and-Refine (visual+text)'),
  ('gemma_three_draft','Check-and-Refine: joint+text+visual (original Gemma recipe)'),
  ('gemma_three_adaptive','Adaptive-Refine: three-draft checker (Gemma)'),
  ('old_adaptive_refine','Previous Adaptive-Refine'),('new_adaptive_refine','Updated six-route Adaptive-Refine')]
 matrix={};records=[]
 for method,title in methods+[('visual_draft','Updated visual draft only (256)'),('textual_draft','Updated textual draft only (512)')]:
  matrix[method]={}
  for f in MODELS:
   value={};source='';timing={};timesource=''
   if method=='g2_global':value=graph.get(f,{});source='b358_global_qwen35_4b' if f=='q35_4b' else 'b341_global_model_suite'
   elif method=='gemma_three_draft':
    value=gemmathree if f=='gemma4_e4b' else {};source='b354_gemma_original_plus_visual'
   elif method=='gemma_three_adaptive':
    value=gemmaadaptive if f=='gemma4_e4b' else {};source='b356_gemma_three_adaptive'
    if value.get('timing_n')==64:
     timing=dict(n=64,mean_seconds=value['timing']['adaptive']);timesource='b356 matched64 fresh adaptive calls'
   elif method=='joint_draft_baseline':
    value=joint.get(f,{});source='b355_joint_draft_baseline'
    if value.get('timing_n')==64:
     timing=dict(n=64,mean_seconds=value['mean_online_seconds']);timesource='b355 standalone joint, matched64 fresh calls'
   elif method.startswith('new_') or method in ['visual_draft','textual_draft']:
    key=method.removeprefix('new_');value=new.get('models',{}).get(f,{}).get('methods',{}).get(key,{})
    source='b349_updated_refine_suite';timing=new.get('timing',{}).get(f,{}).get(key,{})
    if timing.get('n')==64:timesource='b349 matched64, fresh independent execution'
   else:
    key=method.removeprefix('old_');value=old[f][key];source=value.get('source','b339_complete_model_suite');timing=oldtime[f][key];timesource='b346 matched64'
    if method=='visdom':
     control=new.get('timing',{}).get(f,{}).get('fusion',{})
     if control.get('n')==64 and 'mean_seconds' in control:timing=control;timesource='b349 matched64 fusion control'
   complete=value.get('n')==2271 and 'avg3' in value
   row=dict(model=f,method=method,label=title,n=value.get('n',0),graded=value.get('graded',value.get('n',0) if complete else 0),
    strict_pct=value.get('percentages',['','',''])[0] if complete else '',factual_pct=value.get('percentages',['','',''])[1] if complete else '',complete_pct=value.get('percentages',['','',''])[2] if complete else '',avg3=value.get('avg3','') if complete else '',
    quality_source=source,recorded_full_mean_seconds=value.get('observed_mean_seconds',value.get('mean_seconds','')) if complete else '',
    matched64_mean_seconds=timing.get('mean_seconds','') if timing.get('n')==64 else '',timing_source=timesource)
   records.append(row);matrix[method][f]=row
 names=[MODELS[f]['name'] for f in MODELS]
 lines=['# Complete comparison: fixed baselines and updated methods','',
  'Avg3 is the mean of reference-judged correctness, factuality and completeness. Every populated quality cell covers all 2,271 questions. Blank cells are pending or were not run under the stated setup; partial scores are not substituted.', '',
  '| Method | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
 for method,title in methods:
  lines.append('| '+title+' | '+' | '.join(f"{matrix[method][f]['avg3']:.2f}" if matrix[method][f]['avg3']!='' else '' for f in MODELS)+' |')
 if gemmathree:
  lines+=['','The [Gemma three-draft follow-up](../b354_gemma_original_plus_visual/REPORT.md) preserves the original234 fitting questions, existing J/T/R/F answers and labels, source inputs and original training/calibration procedure, adding only the visual candidate. It is separate from the B349 visual/text retraining experiment. It uses joint-start refinement.']
 ablation=ROOT/'experiments/b350_gemma_five_route/RESULTS.json'
 if ablation.exists():
  v=json.loads(ablation.read_text())
  if v.get('complete'):
   lines+=['',f"Gemma follow-up: restoring the previous five routes while retaining the updated checker gives **{v['avg3']:.2f} Avg3**. No fitted tree passed calibration, so it returns exactly the updated Check-and-Refine answers. This is an audited reuse of identical answers, not fresh generation. [Five-route experiment](../b350_gemma_five_route/REPORT.md)."]
 lines+=['','Design provenance: the visual/text draft configuration was advanced after earlier benchmark diagnostic pilots with the two 2B Qwen models. Their full-benchmark comparisons are exploratory design comparisons. Checker parameters, refinement thresholds and route trees use public development questions only. The [earlier confirmation](../b347_visual_text_confirmation/FINDINGS.md) also reports results excluding its initial pilot questions; that study reused exact generation stages rather than measuring fresh online latency.']
 lines+=['','The shared-graph G²-Reader row uses one model-specific graph over all 1,277 documents, with online retrieval and neighbor expansion restricted to each question’s allowed documents. The [Qwen3.5-4B run](../b358_global_qwen35_4b/REPORT.md) is automated through graph construction, QA and grading; its quality cell stays blank until the full audit passes. Previous Check-and-Refine uses joint+text drafts; the updated method uses visual+text drafts and a visual-start editor.', '',
  '## Exact direct candidates used by the updated method','', '| Method | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
 for method in ['visual_draft','textual_draft']:
  lines.append('| '+matrix[method][next(iter(MODELS))]['label']+' | '+' | '.join(f"{matrix[method][f]['avg3']:.2f}" if matrix[method][f]['avg3']!='' else '' for f in MODELS)+' |')
 lines+=['','The updated textual draft uses its original 512-token prompt. It is not relabeled as the existing 256-token textual-RAG baseline. The visual draft uses the same 256-token procedure as visual RAG, from the new execution.', '',
  '## Mean online seconds on the fixed 64-question panel','',
  '| Method | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
 for method,title in methods:
  if method=='g2_global':continue
  lines.append('| '+title+' | '+' | '.join(f"{matrix[method][f]['matched64_mean_seconds']:.2f}" if matrix[method][f]['matched64_mean_seconds']!='' else '' for f in MODELS)+' |')
 lines+=['','The timing panel uses the same 64 questions per model. Updated C&R, updated adaptive and the new fusion control are independent fresh calls on the same allocations. Previous results come from B346 on separate allocations with explicit warmup. G²-Reader has no corresponding warm-panel measurement here; its full-run online means and graph-ingestion times remain in its linked report and raw results.', '',
  '## Descriptive comparison with previous Adaptive-Refine','',
  '| Model | Previous Avg3 | Updated Avg3 | Difference | Independent CAL accepted a tree? | Observed quality difference |', '|---|---:|---:|---:|---|---|']
 for f in MODELS:
  previous=old[f]['adaptive_refine']['avg3'];v=matrix['new_adaptive_refine'][f];policy=new.get('models',{}).get(f,{}).get('policy',{})
  independent=ROOT/'experiments/b351_independent_route_calibration/frozen'/(f+'_policy.json')
  if independent.exists():policy=json.loads(independent.read_text())
  yesno='yes' if policy.get('selected_index') is not None else ('no' if policy else '')
  if v['avg3']=='':cells=['','','']
  else:
   delta=v['avg3']-previous;cells=[f"{v['avg3']:.2f}",f'{delta:+.2f}','at least previous' if delta>=-1e-9 else 'below previous']
  lines.append('| '+MODELS[f]['name']+f' | {previous:.2f} | '+cells[0]+' | '+cells[1]+' | '+yesno+' | '+cells[2]+' |')
 lines+=['','Each experiment is calibrated independently; matching the previous Adaptive-Refine quality is not an acceptance requirement. The previous-quality floor was removed in the [independent calibration follow-up](../b351_independent_route_calibration/REPORT.md). All execution trees and benchmark answers remain unchanged. Calibration acceptance and benchmark comparison are reported separately: no accepted tree means the experimental candidate defaults to updated C&R, not a demonstrated benefit from learned routing. Original policies are preserved.', '',
  'The raw CSV contains all three quality percentages, denominators, quality provenance and explicitly named timing scopes. Recorded full-run means have different execution histories and are not substituted for the matched-panel timing comparison.']
 lines+=['','## G²-Reader offline graph construction','',
  '| Model | Elapsed hours including queue | Allocated GPU hours |','|---|---:|---:|']
 for f in MODELS:
  v=ingestion.get(f,{})
  elapsed=f"{v['elapsed_hours_including_queue']:.2f}" if v else ''
  allocation=f"{v['allocated_gpu_hours']:.2f}" if v else ''
  lines.append('| '+MODELS[f]['name']+' | '+elapsed+' | '+allocation+' |')
 lines+=['','Each graph covers the same 1,277 documents. Elapsed time includes queueing, startup and stage barriers; allocated GPU hours also include idle and interrupted allocations. Shared PDF parsing, smoke QA and grading are excluded. These figures are separate from online answering latency.', '',
  'Source reports: [fixed baselines and previous policies](../b339_complete_model_suite/REPORT.md), [matched warm timing](../b346_matched_warm_timing/REPORT.md), [model-specific shared graphs](../b341_global_model_suite/REPORT.md), [updated checker detail](REPORT.md).']
 lines+=['','## All quality metrics and timing scopes','',
  'Quality covers the full 2,271 questions whenever scores are populated. Warm means use the matched 64-question panel. Recorded full-run means retain the original run history: some legacy runs include first-request effects and G²-Reader includes online graph retrieval. These full-run means are not substituted for the matched timing comparison.', '',
  '| Model | Method | Answers | Graded | Strict | Factual | Complete | Avg3 | Warm mean s (64) | Recorded full mean s |',
  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for f in MODELS:
  for row in [r for r in records if r['model']==f]:
   def cell(key):return f"{row[key]:.2f}" if row[key]!='' else ''
   lines.append('| '+MODELS[f]['name']+' | '+row['label']+f" | {row['n']} | {row['graded']} | "+' | '.join(cell(k) for k in ['strict_pct','factual_pct','complete_pct','avg3','matched64_mean_seconds','recorded_full_mean_seconds'])+' |')
 matched=ROOT/'experiments/b357_original_matched/REPORT.md'
 if matched.exists():
  lines+=['','## Original-setup reproduction for the later models','',
   'Qwen3.5-4B and Qwen3-VL-32B are being rerun with the original checker inputs, BM25@5 development policy inputs, prompts, source-checker training, five routes, GPU-stage cost measurement and calibration rules. These are separate from the earlier later-model runs above. [Reproduction progress and audit](../b357_original_matched/REPORT.md).']
 (HERE/'COMPARISON.md').write_text('\n'.join(lines)+'\n')
 atomic(HERE/'COMPARISON.json',dict(methods=matrix,g2_offline_ingestion=ingestion,model_order=list(MODELS),quality_questions=2271,timing_questions=64,unix=time.time()))
 with (HERE/'COMPARISON.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)

if __name__=='__main__':main()
