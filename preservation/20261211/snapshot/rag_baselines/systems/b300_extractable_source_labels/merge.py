"""Immutable compatibility view, replacing only formerly invalid FIT labels."""
import copy,hashlib,json
from collections import Counter,defaultdict
from systems.b156_native_source_clean_policy.native import read,atomic,write
from systems.b269_teacher_correction_coverage.source_validation import candidate_validity
from systems.b300_extractable_source_labels.run import HERE,OLD,SYSTEM

def main():
 guards=[json.loads((HERE/'preflight'/(str(i)+'.json')).read_text()) for i in range(8)];system_sha=hashlib.sha256(SYSTEM.encode()).hexdigest();fixture_sha=hashlib.sha256((HERE/'PREFLIGHT.jsonl').read_bytes()).hexdigest();assert all(g['passed'] and g['system_sha256']==system_sha and g['fixture_sha256']==fixture_sha for g in guards)
 requests={r['uid']:r for r in read(HERE/'INPUTS.jsonl')};assert all((HERE/'labels'/(uid+'.json')).exists() for uid in requests)
 originals={r['uid']:r for r in read(OLD/'teacher/source_inputs.jsonl')};links=read(HERE/'LINKS.jsonl');groups=defaultdict(list)
 for r in links:groups[r['old_uid']].append(r)
 stats=Counter();details=[]
 for uid,row in originals.items():
  path=OLD/'teacher/source'/(uid+'.json');old=json.loads(path.read_text());merged=copy.deepcopy(old);byid={v['id']:v for v in merged['teacher'].get('candidates',[]) if isinstance(v,dict) and 'id' in v};proof=[]
  for link in groups[uid]:
   cid=link['old_candidate_id'];assert old['annotation_validity'].get(cid) is False
   newrow=requests[link['new_uid']];new=json.loads((HERE/'labels'/(link['new_uid']+'.json')).read_text());assert new['uid']==link['new_uid'];assert all(newrow[k]==row[k] for k in ['question','reference','candidate_pages','policy_chunks']);text=next(c['text'] for c in row['candidates'] if c['id']==cid);assert newrow['candidates'][0]['text']==text
   label=next((v for v in new['teacher'].get('candidates',[]) if isinstance(v,dict) and v.get('id')=='A'),None)
   if not label or not new['annotation_validity'].get('A'):stats['still_invalid']+=1;continue
   # A manually inspected positive flip confused partial-span with full-span
   # recovery. Treat semantic disagreement as unresolved, rather than trusting
   # the most recent presentation. This is a FIT-only gate decided before any
   # student fitting; it is applied identically across all families.
   prior=byid.get(cid,{})
   agrees=prior.get('label_valid') is True and label.get('label_valid') is True and all(type(prior.get(k)) is bool and prior[k]==label[k] for k in ['correct','factually_correct','complete'])
   if not agrees:stats['semantic_disagreement_or_unknown_kept_unresolved']+=1;continue
   for e in label['errors']:
    sentence=next(s for s in newrow['sentences']['A'] if s['id']==e['sentence_id']);assert text[e['start']:e['end']]==e['span']==sentence['text']
   label=copy.deepcopy(label);label['id']=cid;sources={p['id'] for p in row['candidate_pages']}|{c['chunk_id'] for c in row['policy_chunks']};assert candidate_validity(dict(candidates=[label]),new['finish_reason'],[dict(id=cid,text=text)],sources)[cid]
   if label['correct']:assert label['factually_correct'] and label['complete']
   byid[cid]=label;merged['annotation_validity'][cid]=True;stats['new_known' if label['label_valid'] else 'now_source_unknown']+=1
   if label['label_valid']:stats['new_factual_positive' if label['factually_correct'] else 'new_factual_negative']+=1
   proof.append(dict(old_candidate_id=cid,new_uid=link['new_uid'],new_annotation_sha256=hashlib.sha256((HERE/'labels'/(link['new_uid']+'.json')).read_bytes()).hexdigest()));details.append(dict(**link,prior_invalid_raw_label=prior,rejudged_label=label,candidate_text=text,question=row['question'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],teacher_not_human_gold=True))
  merged['teacher']=dict(candidates=list(byid.values()));merged['uid_kind']='Compatibility original-group key, not a new API prompt hash';merged['old_annotation_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();merged['extractive_rejudgments']=proof;merged['preflight_system_sha256']=system_sha;merged['original_valid_labels_not_overwritten']=True
  for cid,valid in old['annotation_validity'].items():
   if valid:assert merged['annotation_validity'][cid] and next(v for v in merged['teacher']['candidates'] if v['id']==cid)==next(v for v in old['teacher']['candidates'] if v['id']==cid)
  atomic(HERE/'merged_source'/(uid+'.json'),merged)
 write(HERE/'REJUDGMENT_DETAILS.jsonl',details);atomic(HERE/'MERGE_AUDIT.json',dict(all_eight_preflights_passed=True,all_three_semantic_flags_must_agree_between_presentations=True,system_sha256=system_sha,fixture_sha256=fixture_sha,all_requests_attempted=len(requests),counts=dict(stats),original_groups=len(originals),old_valid_labels_never_overwritten=True,old_source_files_immutable=True,new_citations_project_to_exact_original_candidate_substrings=True,no_held_source_or_benchmark_labels=True,no_new_questions=True,teacher_not_human_gold=True,rejudgment_and_single_candidate_presentation_not_merely_lossless_quote_normalization=True,no_student_weight_updates_yet=True));print(json.dumps(dict(stats)))
if __name__=='__main__':main()
