"""Training-only trusted correction targets, support checked before supervision."""
import argparse,hashlib,json,os,time
from systems.b241_raw_text_availability.run import SYSTEM as AUDIT_SYSTEM,prompt
from systems.b228_fused_keep_edit_solver.data import ROOT,SOURCE,BANK,KEYS
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b244_supported_raw_text_editor'
SYSTEM='Use the question, current draft, grounded visual note and retrieved source passages. Preserve correct supported draft content. Correct a draft only when the observations establish a better complete answer with matching entity, date, unit and conditions. The note and passages can contain errors; do not infer a correction merely from a conflict. If no supported improvement is established, output only A (KEEP the draft). Otherwise output B on its first line, followed by the corrected concise complete answer. Include every requested item, and give no decision explanation.'
def user(row,state):
 text='Original question:\n'+row['question']+'\n\nCurrent answer draft:\n'+state['joint_answer']+'\n\nGrounded visual evidence note:\n'+state['stages']['ground']['answer']+'\n\nRetrieved source passages:\n'+'\n\n'.join('['+c['chunk_id']+'] '+c['text'] for c in row['policy_chunks'])
 return text+'\n\nReturn only A to keep the draft, or B followed by a source-supported corrected complete answer. Do not explain the decision.'
def prepare():
 src={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};mapping=json.loads((BANK/'teacher/MAP.json').read_text());prior={}
 for r in read(ROOT/'experiments/b241_raw_text_availability/INPUTS.jsonl'):
  if r['arm']=='ground_plus_text':prior[(r['family'],r['id'])]=r
 requests=[];examples=[]
 for f in ['q3','q35']:
  for p in sorted((BANK/'states/fit'/f).glob('*.json')):
   state=json.loads(p.read_text());row=src[state['id']];g=gold[state['id']];uid=mapping['fit::'+f+'::joint::'+state['id']];grade=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];known_correct=all(grade[k] for k in KEYS);audit=None
   if not known_correct:
    lines=[v.strip() for v in state['stages']['ground']['answer'].splitlines() if v.strip()]+['[Retrieved text chunk '+c['chunk_id']+'] '+c['text'] for c in row['policy_chunks']];audit=dict(id=state['id'],family=f,question=g['question'],draft=state['joint_answer'],target=g['reference_answer'],lines=lines);audit['uid']=hashlib.sha256((AUDIT_SYSTEM+prompt(audit)).encode()).hexdigest();requests.append(audit);old=prior.get((f,state['id']))
    if old and prompt(old)==prompt(audit):
     oldpath=ROOT/'experiments/b241_raw_text_availability/labels'/(old['uid']+'.json');dest=HERE/'labels'/(audit['uid']+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
     if oldpath.exists() and not dest.exists():os.link(oldpath,dest)
   examples.append(dict(id=state['id'],family=f,source_group_id=state['source_group_id'],known_joint_fully_correct=known_correct,audit_uid=audit['uid'] if audit else None,question=g['question'],user=user(row,state),trusted_training_target=g['reference_answer']))
 write(HERE/'INPUTS.jsonl',requests);write(HERE/'EXAMPLES.jsonl',examples);atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),training_only=True,confirmation_used=False,independent_of_B243_fresh_quality=True,questions_per_family=512,teacher_requests=len(requests),existing_training_questions_only=True,no_synthetic_questions_added=True,targets='KEEP when joint already fully correct or no fully supported correction exists. Otherwise EDIT to trusted TRAINING reference after teacher verifies all corrections from current draft, ground and the same five existing raw text chunks.',teacher_offline_only=True,student_input_never_contains_reference=True,system=SYSTEM,planned_training=dict(epoch=1,rank=16,learning_rate=5e-5,vision_frozen=True,all_language_attention_and_DeltaNet_gate_targets=True,keep_eos_loss=False,revision_normalization='N/N_EDIT',maximum_context=8192,output_cap=512)))
def build():
 audit={r['uid']:r for r in read(HERE/'INPUTS.jsonl')};out={f:[] for f in ['q3','q35']};counts={f:dict(keep=0,edit=0,unsupported=0) for f in out}
 for r in read(HERE/'EXAMPLES.jsonl'):
  edit=False
  if r['audit_uid']:
   label=json.loads((HERE/'labels'/(r['audit_uid']+'.json')).read_text());assert label['valid'];edit=label['accepted']
  counts[r['family']]['edit' if edit else 'keep']+=1
  if not edit and not r['known_joint_fully_correct']:counts[r['family']]['unsupported']+=1
  target='B\n'+r['trusted_training_target'].strip() if edit else 'A';out[r['family']].append(dict(id=r['id'],source_group_id=r['source_group_id'],target_edit=edit,sample_weight=1.,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=r['user']),dict(role='assistant',content=target)]))
 for f,rows in out.items():assert len(rows)==512;write(HERE/'data'/(f+'.jsonl'),rows)
 atomic(HERE/'DATA_AUDIT.json',dict(families=counts,training_only=True,confirmation_used=False,teacher_labels_not_student_accuracy=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','build']);a=p.parse_args();globals()[a.phase]()
