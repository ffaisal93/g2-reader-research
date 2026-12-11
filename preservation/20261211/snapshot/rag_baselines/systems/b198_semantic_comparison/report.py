"""Development screen; both families must improve against the cheap control."""
import json
from pathlib import Path
import numpy as np
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
HERE=ROOT/'experiments/b198_semantic_comparison'

def main():
    result={}
    for family in ['q3','q35']:
        records=[json.loads(p.read_text()) for p in (HERE/'calibration'/family).glob('*.json')]
        assert len(records)==128,(family,len(records))
        g=np.asarray([r['grades'] for r in records]);v=np.asarray([r['chosen_grade'] for r in records])
        out=dict(joint_quality_percent=(100*g[:,0].mean(0)).tolist(),full_quality_percent=(100*g[:,1].mean(0)).tolist(),
            comparison_quality_percent=(100*v.mean(0)).tolist(),delta_vs_joint_counts=(v-g[:,0]).sum(0).tolist(),
            delta_vs_full_counts=(v-g[:,1]).sum(0).tolist(),full_choices=sum(r['use_full'] for r in records),
            mean_encoder_gpu_seconds=float(np.mean([r['encoder_gpu_seconds'] for r in records])),
            collection_timing_not_actual_cascade_cost=True,calibration_only=True,confirmation_used=False)
        result[family]=out
    (HERE/'RESULTS.json').write_text(json.dumps(dict(models=result,shared_encoder=True,
        promising_both_families=all(min(r['delta_vs_joint_counts'])>=0 and sum(r['delta_vs_joint_counts'])>0 for r in result.values()),
        verified_cost_quality_win=False),indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
