"""Predict the actual fixed solver's Pareto gain, not peer-answer availability."""
import hashlib, json
from systems.b268_dual_verified_cached_solver.data import ROOT, SOURCE, BANK
from systems.b156_native_source_clean_policy.native import read, write, atomic
HERE=ROOT/'experiments/b271_cached_refinement_gain_gate'

def main():
    source={split:{r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')} for split in ['fit','calibration']}
    audit={}
    for family in ['q3','q35']:
        teacher={r['id']:r for r in read(ROOT/'experiments/b265_source_aware_policy_labels/grades/fit'/(family+'.jsonl'))}
        rows=[];counts=dict(fit=0,calibration=0,pareto_gain_before_source_veto=0,fit_refine=0,source_veto=0)
        for old in read(ROOT/'experiments/b251_visual_value_critic/data'/(family+'.jsonl')):
            split=old['split'];qid=old['id'];r=source[split][qid];bank=json.loads((BANK/'states'/split/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text());j,ref=old['grades']['joint'],old['grades']['full'];gain=all(b>=a for a,b in zip(j,ref)) and any(b>a for a,b in zip(j,ref));veto=False
            if split=='fit':
                counts['pareto_gain_before_source_veto']+=gain;t=teacher.get(qid)
                if gain and t and all(t['valid'].values()):veto=any(b<a for a,b in zip(t['source_grades']['joint'],t['source_grades']['full']))
                counts['source_veto']+=veto;counts['fit_refine']+=gain and not veto
            counts[split]+=1
            assert bank['joint_answer']==bank['generation']['answer'],('Natural training history differs from raw base answer',qid)
            rows.append(dict(id=qid,source_group_id=r['source_group_id'],split=split,question=r['question'],candidate_pages=r['candidate_pages'],policy_chunks=r['policy_chunks'],draft=bank['joint_answer'],ground=bank['stages']['ground']['answer'],action=int(gain and not veto),source_veto=veto,grades=old['grades'],original_full_answer=bank['reference_answer'] or bank['joint_answer'],original_solve_gpu_seconds=bank['stages']['solve']['generation_gpu_seconds']))
        assert counts['fit']==512 and counts['calibration']==128
        assert not {r['source_group_id'] for r in rows if r['split']=='fit'} & {r['source_group_id'] for r in rows if r['split']=='calibration'}
        write(HERE/'data'/(family+'.jsonl'),rows);audit[family]=counts
    atomic(HERE/'DATA_AUDIT.json',dict(families=audit,no_new_teacher_generation=True,no_new_answer_generator=True,no_future_solver_answer_in_gate_inputs=True,operator='Original base preserving SOLVE sees Q + draft + targeted visual note, as in frozen native baseline.',label='REFINE only if the actually generated original solver improves at least one primary metric without harming any; veto known paired source regressions in FIT. Ties and tradeoffs KEEP.',training='All512 native FIT questions, one epoch; no calibration weight updates.',calibration='Actual greedy draft cache; select mode/threshold on one source-group half; check the other half.',no_quality_or_cost_claim=True))

if __name__=='__main__':main()
