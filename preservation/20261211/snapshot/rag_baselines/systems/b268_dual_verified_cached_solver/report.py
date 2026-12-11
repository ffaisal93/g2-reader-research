"""One threshold from one development half; no readjustment on the check half."""
import hashlib,json
import numpy as np
from sklearn.model_selection import GroupKFold
from systems.b268_dual_verified_cached_solver.data import HERE,ROOT,BANK
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 mapping=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 def meets(v,j,r,idx):return bool((v[idx].sum(0)>=np.maximum(j[idx].sum(0),r[idx].sum(0))-.01*len(idx)).all() and v[idx].sum()>=max(j[idx].sum(),r[idx].sum()))
 for family in ['q3','q35']:
  labels={r['id']:r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='calibration'};out[family]={}
  for mode in ['public','trained']:
   rows=[json.loads(p.read_text()) for p in sorted((HERE/'calibration'/family/mode).glob('*.json'))];assert len(rows)==128;p=np.asarray([r['probability_B'] for r in rows]);j=np.asarray([labels[r['id']]['grades']['joint'] for r in rows]);reference=np.asarray([labels[r['id']]['grades']['full'] for r in rows]);edits=[];oldcost=[]
   for r in rows:
    g=json.loads((HERE/'teacher/primary'/(mapping[family+'::'+mode+'::'+r['id']]+'.json')).read_text())['judge'];edits.append([int(g[k]) for k in ['correct','factually_correct','complete']]);old=json.loads((BANK/'states/calibration'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());oldcost.append(old['stages']['solve']['generation_gpu_seconds'])
   edits=np.asarray(edits);oldcost=np.asarray(oldcost);query=np.asarray([r['query_forward_gpu_seconds'] for r in rows]);decode=np.asarray([r['edit_generation_gpu_seconds'] for r in rows]);groups=[labels[r['id']]['source_group_id'] for r in rows];select,check=next(iter(GroupKFold(2).split(np.arange(128),groups=groups)));unique=np.unique(p[select]);grid=np.r_[-1e30,(unique[:-1]+unique[1:])/2,1e30];options=[]
   for tau in grid:
    use=p>tau;v=np.where(use[:,None],edits,j);forecast=float((oldcost[select]-query[select]-decode[select]*use[select]).sum())
    if meets(v,j,reference,select):options.append(dict(threshold=float(tau),score=int(v[select].sum()),forecast_tail_gpu_saved=forecast,selected_edit_cases=int(use[select].sum())))
   choice=max(options,key=lambda v:(v['score'],v['forecast_tail_gpu_saved'],-v['selected_edit_cases'])) if options else None;profile=None
   if choice:
    use=p>choice['threshold'];v=np.where(use[:,None],edits,j);quality=meets(v,j,reference,check);saving=float((oldcost[check]-query[check]-decode[check]*use[check]).sum());changed=np.asarray([r['edit_answer'].strip()!=labels[r['id']]['draft'].strip() for r in rows]);selected_changes=check[use[check]&changed[check]];profile=dict(threshold=choice['threshold'],check_cases=len(check),check_percent=(100*v[check].mean(0)).tolist(),check_joint=(100*j[check].mean(0)).tolist(),check_reference=(100*reference[check].mean(0)).tolist(),check_always_edit=(100*edits[check].mean(0)).tolist(),check_edit_cases=int(use[check].sum()),check_changed_answers=len(selected_changes),check_repairs_vs_joint=((v[check]-j[check])>0).sum(0).tolist(),check_harms_vs_joint=((v[check]-j[check])<0).sum(0).tolist(),quality_floor=quality,forecast_tail_gpu_saved=saving,eligible_for_source_and_serving_check=bool(quality and saving>0 and len(selected_changes)>0 and use[check].sum()<len(check)),actual_cost_and_source_faithfulness_not_yet_validated=True);atomic(HERE/'frozen'/family/(mode+'.json'),dict(threshold=choice['threshold'],mode=mode,selection_ids=[rows[i]['id'] for i in select],check_ids=[rows[i]['id'] for i in check],selected_changed_check_ids=[rows[i]['id'] for i in selected_changes],teacher_online=False))
   out[family][mode]=dict(selection_choice=choice,development_check=profile,mean_query_forward_gpu_seconds=float(query.mean()),mean_forced_edit_decode_gpu_seconds=float(decode.mean()),always_edit_percent=(100*edits.mean(0)).tolist())
 selected={}
 for family, modes in out.items():
  candidates=[mode for mode, value in modes.items() if value['selection_choice'] is not None]
  if not candidates:
   selected[family]=dict(mode=None,eligible=False);continue
  def rank(mode):
   choice=modes[mode]['selection_choice']
   return (choice['score'],choice['forecast_tail_gpu_saved'],-choice['selected_edit_cases'],mode=='public')
  mode=max(candidates,key=rank);profile=modes[mode]['development_check'];selected[family]=dict(mode=mode,selection_choice=modes[mode]['selection_choice'],development_check=profile,eligible=profile['eligible_for_source_and_serving_check'])
  frozen=json.loads((HERE/'frozen'/family/(mode+'.json')).read_text());frozen['mode_chosen_from_selection_half_only']=True;atomic(HERE/'frozen'/family/'selected.json',frozen)
 atomic(HERE/'POLICY_RESULTS.json',dict(families=out,selected=selected,common_selected_method_eligible_for_next_check=all(v['eligible'] for v in selected.values()),common_method_eligible_for_next_check=all(v['trained']['development_check'] and v['trained']['development_check']['eligible_for_source_and_serving_check'] for v in out.values()),no_success_claim=True,forecasts_not_actual_serving=True,reused_development_not_untouched_test=True,reference_based_primary_protocol_unchanged=True,source_audit_and_fresh_confirmation_required=True,mode_choice_uses_only_selection_half_score_then_cost=True))
if __name__=='__main__':main()
