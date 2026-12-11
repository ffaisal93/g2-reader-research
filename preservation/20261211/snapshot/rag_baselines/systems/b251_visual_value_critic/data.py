"""Visual decision supervision; frozen FIT/CAL, no confirmation inputs."""
import hashlib,json
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic,write
HERE=ROOT/'experiments/b251_visual_value_critic'
SYSTEMS={
 'value':'Decide whether further targeted visual inspection and evidence-based refinement would help this document-QA draft. Inspect the supplied pages and supporting text. A means retain the draft: the evidence offers no reliable improvement, or revision risks losing supported information. B means continue: inspection could correct an error or fill a requested missing part. This is a computation decision, not a claim that every retained answer is perfect. Return only A or B.',
 'adequacy':'Check this document-QA draft against the supplied pages and supporting text. A means the draft correctly and completely answers every requested part and its claims are supported. B means it is incorrect, incomplete, unsupported, or uncertain. Check entity, time, unit, row, column, and panel bindings. Return only A or B.'}
KEYS=['correct','factually_correct','complete']
def encoded(reader,row,kind):
 from systems.b139_shared_prefix_controller.run import context
 pages=row['candidate_pages'];content=[]
 for p in pages:content.extend([dict(type='text',text=p['id']+':'),dict(type='image')])
 content.append(dict(type='text',text='Question:\n'+row['question']+'\n\nCurrent draft:\n'+row['draft']+'\n\nRetrieved supporting text:\n'+context(row['policy_chunks'])))
 messages=[dict(role='system',content=SYSTEMS[kind]),dict(role='user',content=content)]
 prompt=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
 inputs=reader.processor(text=[prompt],images=reader.images(pages),return_tensors='pt')
 assert inputs['input_ids'].shape[1]<=16384,(row['id'],inputs['input_ids'].shape)
 return inputs

def main():
 bank=ROOT/'experiments/b194_joint_reuse_value';mapping=json.loads((bank/'teacher/MAP.json').read_text());audit={}
 for fam in ['q3','q35']:
  records=[]
  for split in ['fit','calibration']:
   source={r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')}
   for p in sorted((bank/'states'/split/fam).glob('*.json')):
    r=json.loads(p.read_text());row=source[r['id']];g={arm:[int(json.loads((bank/'teacher/primary'/(mapping[split+'::'+fam+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for arm in ['joint','full']}
    if not r['reference_answer'].strip():g['full']=g['joint']
    records.append(dict(id=r['id'],question=row['question'],source_group_id=row['source_group_id'],split=split,candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],draft=r['joint_answer'],grades=g,targets=dict(value='A' if all(a>=b for a,b in zip(g['joint'],g['full'])) else 'B',adequacy='A' if all(g['joint']) else 'B')))
  assert len(records)==640
  write(HERE/'data'/(fam+'.jsonl'),records)
  audit[fam]={split:{kind:{label:sum(r['split']==split and r['targets'][kind]==label for r in records) for label in ['A','B']} for kind in SYSTEMS} for split in ['fit','calibration']}
 atomic(HERE/'DATA_AUDIT.json',dict(families=audit,input_fields=['question','current draft','five actual retrieved images','same actual retrieved supporting text'],gold_or_future_answers_in_inputs=False,paper_ids_in_inputs=False,fit_questions_per_family=512,calibration_questions_per_family=128,confirmation_loaded=False,teacher_only_offline_labels=True))
if __name__=='__main__':main()
