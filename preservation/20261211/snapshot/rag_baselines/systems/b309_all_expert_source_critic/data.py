"""Four actual expert styles, repaired valid labels; same234 eligible FIT Qs."""
import hashlib,json
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b309_all_expert_source_critic';OLD=ROOT/'experiments/b296_actual_expert_training';DATA=ROOT/'experiments/b297_expert_readout_repair';EXTRA=ROOT/'experiments/b298_expanded_source_calibration';LABEL=ROOT/'experiments/b300_extractable_source_labels';FAMILIES=['q3','q35','gemma4_e4b'];ARMS=['joint','text','refined','fusion'];KEYS=['correct','factually_correct','complete']
def main():
 guard=json.loads((LABEL/'MERGE_AUDIT.json').read_text());assert guard['all_three_semantic_flags_must_agree_between_presentations'] and guard['old_valid_labels_never_overwritten'];sm=json.loads((OLD/'teacher/SOURCE_MAP.json').read_text());blocked=set(json.loads((OLD/'teacher/WITHHELD_QUESTIONS.json').read_text())['ids']);summary={};hashes={}
 for f in FAMILIES:
  fit=[];feature=[];unknown=[];coverage={a:0 for a in ARMS}
  for r in read(DATA/'inputs'/(f+'.jsonl'))+read(EXTRA/'inputs'/(f+'.jsonl')):
   if r.get('split')=='fit' and r['id'] in blocked:continue
   feature.append(r)
   if r.get('split')!='fit':continue
   m=sm[f+'::'+r['id']];p=LABEL/'merged_source'/(m['uid']+'.json');v=json.loads(p.read_text());hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();labels={v['id']:v for v in v['teacher']['candidates']};quality={};enabled={};seen=set()
   for a in ARMS:
    cid=m['arms'][a];text=r['answers'][a];valid=False;value=[0,0,0]
    if not text.strip():valid=True
    elif cid and v['annotation_validity'].get(cid) and labels[cid].get('label_valid') is True:valid=True;value=[int(labels[cid][k]) for k in KEYS]
    enabled[a]=valid and text not in seen;quality[a]=value
    if enabled[a]:seen.add(text);coverage[a]+=1
   
   if any(enabled.values()):fit.append(dict(r,supervision_enabled=enabled,quality=quality))
   else:unknown.append(r['id'])
  assert len(fit)+len(unknown)==234 and len(feature)==432;write(HERE/'data'/(f+'.jsonl'),fit);write(HERE/'inputs'/(f+'.jsonl'),feature);summary[f]=dict(eligible_fit_contexts=234,fit_contexts=len(fit),wholly_unknown_fit_contexts_not_fitted=unknown,unique_proposal_supervision=coverage,read_only_feature_contexts=432)
 atomic(HERE/'PROTOCOL.json',dict(summary=summary,recipe='Fresh source-only r8 alpha16 adapter, all language Linear modules, four epochs, same optimizer and base as B292. Actual J/T/R/F unique valid proposals, repaired labels, equal context/metric weight. No future proposal at an early query.',teacher_labels_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),no_new_questions=True,no_qa_weight_updates=True,no_public_test_weight_fitting=True,no_online_teacher=True,no_main_table_change=True));print(json.dumps(summary))
if __name__=='__main__':main()
