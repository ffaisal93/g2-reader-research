"""Calibrate prompt-only and trained late policies; no new evaluation data."""
import hashlib,json,time
import numpy as np
from sklearn.metrics import roc_auc_score
from systems.b138_state_aware_cascade.runner import atomic
from systems.b146_cached_confidence_probe.learn import safe_margin
from pathlib import Path
HERE=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b153_paired_repair_value')
def main():
    assert not (HERE/'frozen/READY.json').exists(),'Do not overwrite a calibrated policy'
    out={}
    for family in ['q3','q35','gemma4_e4b']:
        rows=[r for r in map(json.loads,(HERE/'data'/(family+'.jsonl')).read_text().splitlines()) if r['cascade_split']=='calibration'];eligible=np.array([bool(r['draft'].strip()) for r in rows]);bad=np.array([r['target']=='B' for r in rows]);delta=np.array([np.array(r['first_score'])-np.array(r['full_score']) for r in rows]);full=np.array([r['full_gpu_seconds'] for r in rows]);solver=np.array([r['solver_gpu_seconds'] for r in rows]);points=[]
        for variant,folder in [('base','calibration_base'),('trained','calibration')]:
            values=[json.loads((HERE/folder/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];scores=np.array([v['policy']['probability_A'] for v in values]);cost=np.array([v['policy']['gpu_seconds'] for v in values]);margin=safe_margin(scores,bad,eligible);accept=eligible&(scores>=margin);assert not (accept&bad).any();saving=float(100*((accept*solver-cost).sum()/full.sum()));oracle=float(100*(((~bad&eligible)*solver-cost).sum()/full.sum()))
            point={'variant':variant,'accepted':int(accept.sum()),'n':86,'calibration_any_metric_harms':0,'calibration_delta_strict_factual_complete_pp':(100*(delta*accept[:,None]).mean(0)).tolist(),'solver_only_gpu_saving_forecast_percent':saving,'oracle_solver_saving_forecast_percent':oracle,'mean_classifier_gpu_seconds':float(cost.mean()),'roc_auc':float(roc_auc_score((~bad)[eligible],scores[eligible])),'margin':float(margin) if np.isfinite(margin) else str(margin),'candidate_is_not_certified_intrinsically_correct':True}
            head={'family':family,'variant':variant,'profile':rows[0]['profile'],'prefix':rows[0]['prefix'],'margin':point['margin'],'enabled':bool(accept.any()),'adapter_path':str(HERE/'checkpoints'/family/'adapter') if variant=='trained' else None,'selection':point};dest=HERE/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);atomic(dest/(variant+'.json'),head);points.append(point);print(json.dumps({'family':family,**point}),flush=True)
        chosen=max(points,key=lambda v:v['solver_only_gpu_saving_forecast_percent']);head=json.loads((HERE/'frozen'/family/(chosen['variant']+'.json')).read_text());atomic(HERE/'frozen'/family/'selected.json',head);out[family]={'selected':chosen,'alternatives':points,'forecast_promising':chosen['solver_only_gpu_saving_forecast_percent']>=5}
    atomic(HERE/'frozen/READY.json',{'models':out,'all_models_forecast_promising':all(v['forecast_promising'] for v in out.values()),'scope':'Existing source-disjoint calibration only; actual matched serving and grading still required','evidence_generated_for_training_used_at_inference':False,'new_evaluation_records_used':False,'target':'Avoid buying the final solver when it would improve none of the three quality metrics','fixed_before_native_confirmation_unix':time.time()})
if __name__=='__main__':main()
