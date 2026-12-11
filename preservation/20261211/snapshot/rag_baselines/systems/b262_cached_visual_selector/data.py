"""Fixed small learning-curve pilot; natural FIT plus source-checked interventions."""
import hashlib,json
from systems.b262_cached_visual_selector.smoke import HERE,ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,write,atomic

def main():
 augmentation=read(ROOT/'experiments/b263_source_checked_recovery/AUGMENTATION.jsonl');audit={}
 for family in ['q3','q35']:
  out=[]
  for split in ['fit','calibration']:
   source={r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')};rows=[r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(family+'.jsonl')) if r['split']==split]
   if split=='fit':rows=[r for s in ['prose','figure_or_table'] for r in sorted([r for r in rows if source[r['id']]['stratum']==s],key=lambda r:hashlib.sha256(('cached-selector-pilot262'+r['id']).encode()).hexdigest())[:64]]
   for r in rows:
    state=json.loads((BANK/'states'/split/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());out.append(dict(r,alternative=state['reference_answer'],ground=state['stages']['ground']['answer'],intervention=False))
  source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')}
  for r in augmentation:
   if r['family']!=family:continue
   row=source[r['source_question_id']];state=json.loads((BANK/'states/fit'/family/(hashlib.sha256(r['source_question_id'].encode()).hexdigest()+'.json')).read_text());out.append(dict(id=r['id'],source_question_id=r['source_question_id'],source_group_id=r['source_group_id'],question=r['question'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],split='fit',draft=r['draft'],alternative=r['refined'],ground=state['stages']['ground']['answer'],grades=r['grades'],intervention=True))
  for r in out:r['target']='B' if sum(r['grades']['full'])>sum(r['grades']['joint']) else 'A'
  fit=[r for r in out if r['split']=='fit'];cal=[r for r in out if r['split']=='calibration'];assert not {r['source_group_id'] for r in fit}&{r['source_group_id'] for r in cal};write(HERE/'data'/(family+'.jsonl'),out);audit[family]=dict(natural_fit=128,source_checked_interventions=sum(r['intervention'] for r in fit),calibration=len(cal),targets={t:sum(r['target']==t for r in fit) for t in ['A','B']},paired_variants_grouped_by_source=True)
 atomic(HERE/'DATA_AUDIT.json',dict(families=audit,learning_curve_pilot=True,no_eval_records=True,source_checked_interventions_teacher_not_human_gold=True))
if __name__=='__main__':main()
