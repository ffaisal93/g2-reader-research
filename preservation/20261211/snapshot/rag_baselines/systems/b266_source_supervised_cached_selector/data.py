"""Same pilot questions; source-valid preferences and matched draft controls."""
import hashlib,json
from pathlib import Path
from systems.b262_cached_visual_selector.smoke import ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b266_source_supervised_cached_selector'

def main():
 audited=ROOT/'experiments/b265_source_aware_policy_labels';pairs={r['id']:r for r in read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl')};augment=read(ROOT/'experiments/b263_source_checked_recovery/AUGMENTATION.jsonl');summary={}
 for family in ['q3','q35']:
  original=read(ROOT/'experiments/b262_cached_visual_selector/data'/(family+'.jsonl'));out=[]
  for split in ['fit','calibration']:
   labels={r['id']:r for r in read(audited/'grades'/split/(family+'.jsonl'))}
   for r in [r for r in original if r['split']==split and not r['intervention']]:
    label=labels[r['id']];valid=all(label['valid'].values())
    if split=='fit' and not valid:continue
    r=dict(r,source_grades=label['source_grades'],source_labels_valid=valid)
    if split=='fit':r['reference_only_grades']=r['grades'];r['grades']=label['source_grades']
    out.append(r)
  source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')}
  for r in [r for r in augment if r['family']==family]:
   pair=pairs[r['id']];row=source[r['source_question_id']];state=json.loads((BANK/'states/fit'/family/(hashlib.sha256(r['source_question_id'].encode()).hexdigest()+'.json')).read_text());grades={arm:[int(g[0] and g[2]),g[1],g[2]] for arm,g in r['grades'].items()}
   common=dict(source_question_id=r['source_question_id'],source_group_id=r['source_group_id'],question=r['question'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],split='fit',alternative=r['refined'],ground=state['stages']['ground']['answer'],intervention=True)
   out.append(dict(common,id=r['id'],draft=r['draft'],grades=grades))
   # Same Q/images/text/G/alternative. Only the draft fact changes; no fabricated fallback outcome.
   out.append(dict(common,id=r['id']+'_supported_control',draft=pair['positive_draft'],grades=dict(joint=[1,1,1],full=grades['full']),matched_supported_control=True))
  seen={};conflicts=set();dedup=[]
  for r in out:
   identity=(r['split'],r['question'],r['draft'],r['alternative'],r['ground'])
   if identity in seen:
    if seen[identity]['grades']!=r['grades']:conflicts.add(identity)
    continue
   seen[identity]=r;r['target']='B' if sum(r['grades']['full'])>sum(r['grades']['joint']) else 'A';dedup.append(r)
  out=[r for r in dedup if (r['split'],r['question'],r['draft'],r['alternative'],r['ground']) not in conflicts];fit=[r for r in out if r['split']=='fit'];cal=[r for r in out if r['split']=='calibration'];assert len(cal)==128;assert not {r['source_group_id'] for r in fit}&{r['source_group_id'] for r in cal};write(HERE/'data'/(family+'.jsonl'),out);summary[family]=dict(natural_source_valid_fit=sum(not r['intervention'] for r in fit),intervention_and_matched_control_fit=sum(r['intervention'] for r in fit),conflicting_duplicate_contexts_excluded=len(conflicts),calibration=128,calibration_paired_source_labels=sum(r['source_labels_valid'] for r in cal),targets={t:sum(r['target']==t for r in fit) for t in ['A','B']})
 atomic(HERE/'DATA_AUDIT.json',dict(families=summary,teacher_labels_not_human_gold=True,calibration_weights_never_updated=True,no_benchmark_records_used=True,matched_controls_share_question_and_sources=True,unknown_source_FIT_pairs_excluded_not_labeled_false=True,reference_only_eval_protocol_unchanged=True))
if __name__=='__main__':main()
