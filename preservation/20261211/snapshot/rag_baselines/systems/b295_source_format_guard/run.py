"""Development-only stronger calibration guard; no new QA or training.

Same B293 actors, source critic, finite threshold grid and online program.
Require all three quality floors in each TRAIN source format rather than
allowing chart gains to hide losses on native papers. Formats are used only
in offline calibration; no format or dataset label is an online feature.
This is a new development screen, not independent confirmation.
"""
import argparse,hashlib,json,time
import numpy as np
from systems.b292_trained_source_critic.data import HERE as SOURCE,FAMILIES,ACTORS
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b295_source_format_guard'
CONTROL=ROOT/'experiments/b288_full_reference_controls'

def main(families=None):
    split=json.loads((SOURCE/'CALIBRATION_SPLIT.json').read_text());rows=[r for r in read(SOURCE/'data/q3.jsonl') if r['split']=='validation'];sel=np.asarray([r['id'] in split['selection_ids'] for r in rows]);check=~sel;domains=[np.asarray([r['curriculum']==k for r in rows]) for k in ['native_fit','human_chart_train']];am=json.loads((ACTORS/'teacher/MAP.json').read_text());rm=json.loads((CONTROL/'MAP.json').read_text());result=json.loads((HERE/'RESULTS.json').read_text())['models'] if (HERE/'RESULTS.json').exists() else {}
    def grade(uid):
        v=json.loads((ACTORS/'teacher/primary'/(uid+'.json')).read_text())['judge'];return [int(v[k]) for k in ['correct','factually_correct','complete']]
    for family in families or FAMILIES:
        values=[];costs=[];scores=[];querycost=[];texts=[]
        for row in rows:
            stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';e=json.loads((SOURCE/'evaluation'/family/stem).read_text());a=json.loads((ACTORS/'records'/family/stem).read_text());r=json.loads((CONTROL/'records'/family/stem).read_text());values.append([grade(am[family+'::joint::'+row['id']]),grade(am[family+'::text::'+row['id']]),grade(rm[family+'::'+row['id']])]);costs.append([a['arms']['joint']['generation_gpu_seconds'],a['arms']['text']['generation_gpu_seconds'],r['stages']['search']['generation_gpu_seconds'],sum(r['stages'][k]['generation_gpu_seconds'] for k in ['locate','ground','solve']),e['source_snapshot_gpu_seconds']]);scores.append([e['scores'][k]['minimum_quality'] for k in ['joint','text','refined']]);querycost.append([e['scores'][k]['gpu_seconds'] for k in ['joint','text','refined']]);texts.append([a['arms']['joint']['answer'],a['arms']['text']['answer'],r['answer']])
        values=np.asarray(values);costs=np.asarray(costs);scores=np.asarray(scores);querycost=np.asarray(querycost);baseline=costs[:,0]+costs[:,2]+costs[:,3];profiles=[];states={};controls=[values[:,k] for k in range(3)];control_costs=[costs[:,0],costs[:,1],baseline]
        for tj in [0,.5,.75,.9,.95,1]:
            for try_text in [False,True]:
                for tt in [0,.5,.75,.9,.95,1]:
                    key=f'{tj}/{int(try_text)}/{tt}';route=[];spent=[];refine=[]
                    for i in range(len(rows)):
                        jc,tc,search,tail,snapshot=costs[i]
                        if tj==0:route.append(0);spent.append(jc);refine.append(False);continue
                        if tj>=1 and try_text and tt==0:route.append(1);spent.append(tc);refine.append(False);continue
                        total=jc+search+snapshot;scored={};observed=[0]
                        if tj<1:
                            total+=querycost[i,0];scored[texts[i][0]]=True
                            if scores[i,0]>tj:route.append(0);spent.append(total);refine.append(False);continue
                        if try_text and tt<1:
                            total+=tc;observed.append(1)
                            if tt>0 and texts[i][1] not in scored:total+=querycost[i,1];scored[texts[i][1]]=True
                            if tt==0 or scores[i,1]>tt:route.append(1);spent.append(total);refine.append(False);continue
                        total+=tail;observed.append(2);refine.append(True)
                        # No unseen T answer can supply a free R score. Query
                        # reuse is only for strings observed in this trajectory.
                        if len({texts[i][k] for k in observed})>1:
                            for k in observed:
                                if texts[i][k] not in scored:total+=querycost[i,k];scored[texts[i][k]]=True
                        best=max(observed,key=lambda k:(scores[i,k],-k));route.append(best);spent.append(total)
                    route=np.asarray(route);spent=np.asarray(spent);value=values[np.arange(len(rows)),route];count=value[sel].sum(0);target=np.maximum.reduce([v[sel].sum(0) for v in controls]);feasible=bool(np.all(count>=target) and all(np.all(value[sel & domain].sum(0)>=np.maximum.reduce([v[sel & domain].sum(0) for v in controls])) for domain in domains));budget=float(spent[sel].sum());dominated=any(np.all(v[sel].sum(0)>=count) and float(c[sel].sum())<=budget and (np.any(v[sel].sum(0)>count) or float(c[sel].sum())<budget) for v,c in zip(controls,control_costs));kind='compiled_joint' if tj==0 else 'compiled_text' if tj>=1 and try_text and tt==0 else 'adaptive_late';profiles.append(dict(key=key,joint_threshold=tj,try_text=try_text,text_threshold=tt,kind=kind,counts=count.tolist(),selection_feasible=feasible,selection_dominated_by_fixed=bool(dominated),forecast_gpu_seconds=budget,refinements=int(np.asarray(refine)[sel].sum())));states[key]=(route,value,spent,np.asarray(refine))
        eligible=[p for p in profiles if p['selection_feasible'] and not p['selection_dominated_by_fixed'] and p['forecast_gpu_seconds']<=float(baseline[sel].sum())];choice=max(eligible,key=lambda p:(sum(p['counts']),-p['forecast_gpu_seconds'])) if eligible else None;held=None
        if choice:
            route,value,spent,refine=states[choice['key']];count=value[check].sum(0);target=np.maximum.reduce([v[check].sum(0) for v in controls]);held=dict(n=int(check.sum()),counts=count.tolist(),joint_counts=controls[0][check].sum(0).tolist(),text_counts=controls[1][check].sum(0).tolist(),full_counts=controls[2][check].sum(0).tolist(),quality_floor=bool(np.all(count>=target) and all(np.all(value[check & domain].sum(0)>=np.maximum.reduce([v[check & domain].sum(0) for v in controls])) for domain in domains)),routes=np.bincount(route[check],minlength=3).tolist(),refinements=int(refine[check].sum()),forecast_gpu_seconds=float(spent[check].sum()),reference_forecast_gpu_seconds=float(baseline[check].sum()),extra_r_query_reused_only_for_actual_duplicate=True)
            folder=SOURCE/'training'/family;atomic(HERE/'frozen'/(family+'.json'),dict(joint_threshold=choice['joint_threshold'],try_text=choice['try_text'],text_threshold=choice['text_threshold'],late_rule='Highest minimum of the three source-conditioned quality scores among actually observed answers; exact ties keep the earlier answer.',adapter=str(folder/'adapter'),quality_head=str(folder/'quality_head.pt'),adapter_sha256=hashlib.sha256((folder/'adapter/adapter_model.safetensors').read_bytes()).hexdigest(),head_sha256=hashlib.sha256((folder/'quality_head.pt').read_bytes()).hexdigest(),no_question_lookup_or_online_teacher=True))
            write(HERE/'decisions'/(family+'.jsonl'),[dict(id=row['id'],subset='selection' if sel[i] else 'check',curriculum=row['curriculum'],route=int(route[i]),refinement_executed=bool(refine[i]),scores=scores[i].tolist(),selected_answer=texts[i][route[i]],joint_answer=texts[i][0],text_answer=texts[i][1],refined_answer=texts[i][2],selected_quality=values[i,route[i]].tolist(),joint_quality=values[i,0].tolist(),text_quality=values[i,1].tolist(),refined_quality=values[i,2].tolist(),source_pages=row['candidate_pages'],analysis_only_not_an_online_route_lookup=True) for i,row in enumerate(rows)])
        result[family]=dict(choice=choice,held_source_check=held,preliminary_eligible=bool(choice and choice['kind']=='adaptive_late' and held['quality_floor'] and held['forecast_gpu_seconds']<held['reference_forecast_gpu_seconds']),not_actual_serving=True);atomic(HERE/(family+'_PROFILES.json'),profiles)
    atomic(HERE/'RESULTS.json',dict(models=result,offline_source_format_guards=True,no_online_format_labels=True,new_development_screen_not_confirmation=True,common_eligible=len(result)==len(FAMILIES) and all(v['preliminary_eligible'] for v in result.values()),same_frozen_critic_and_same_selection_check_sources=True,selection_only_calibration=True,late_refined_actor_not_in_critic_weight_fit=True,existing_development_not_fresh_evaluation=True,no_success_claim=True));print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',action='append',choices=FAMILIES);main(p.parse_args().family)
