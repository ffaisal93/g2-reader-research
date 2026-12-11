"""Relative keep/edit supervision; no future candidate or gold in model input."""
import json,time
from systems.b219_matched_pair_selector.data import ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b228_fused_keep_edit_solver';KEYS=['correct','factually_correct','complete']
SYSTEM='Use the original question, current answer draft, and grounded visual evidence to decide whether a correction is needed. The evidence note may contain mistakes. Preserve supported correct draft content and include every requested answer item. If the evidence does not justify a better answer, output only A, meaning KEEP the current draft. Otherwise output B on the first line and the corrected complete concise final answer on the next line. Prioritize precise visible facts and preserve names, values, units, conditions, and comparisons. Do not explain your decision.'
def user(row,state):return 'Original question:\n'+row['question']+'\n\nCurrent answer draft:\n'+state['joint_answer']+'\n\nGrounded visual evidence:\n'+state['stages']['ground']['answer']
def main():
 mapping=json.loads((BANK/'teacher/MAP.json').read_text());source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};audit={}
 for f in ['q3','q35']:
  rows=[];counts=[0,0]
  for p in sorted((BANK/'states/fit'/f).glob('*.json')):
   r=json.loads(p.read_text());grades=[]
   for arm in ['joint','full']:
    uid=mapping['fit::'+f+'::'+arm+'::'+r['id']];g=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];grades.append(tuple(int(g[k]) for k in KEYS))
   better=grades[1]>grades[0] and all(grades[1]);target='B\n'+r['reference_answer'].strip() if better else 'A';counts[int(better)]+=1;rows.append(dict(id=r['id'],source_group_id=r['source_group_id'],sample_weight=1.,target_edit=better,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(source[r['id']],r)),dict(role='assistant',content=target)]))
  write(HERE/'data'/(f+'.jsonl'),rows);audit[f]=dict(records=len(rows),keep=counts[0],edit=counts[1])
 atomic(HERE/'DATA_AUDIT.json',dict(created_unix=time.time(),families=audit,label_rule='EDIT only when actual generated refinement is independently judged fully correct, factual, complete and lexicographically better than joint; otherwise KEEP. This is relative improvement supervision, not proof that all kept drafts are correct.',future_refinement_answer_is_target_only=True,gold_answers_offline_judge_only=True,confirmation_used=False,weights='One uniform-weight example per FIT question; no action-frequency reweighting.',epoch=1,vision_frozen=True,solver_only_adapter=True,loss='Equal weight first-token keep/edit cross-entropy and mean remaining-target-token cross-entropy; same fixed rule for both families.'))
if __name__=='__main__':main()
