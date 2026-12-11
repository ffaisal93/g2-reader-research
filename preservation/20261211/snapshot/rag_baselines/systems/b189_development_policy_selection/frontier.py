"""Prespecified secondary cost/quality tradeoff; development data only."""
import hashlib,json,time
from pathlib import Path
from systems.b189_development_policy_selection.run import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic

def main():
    while not (HERE/'DEVELOPMENT_SELECTION.json').exists():time.sleep(20)
    source=json.loads((HERE/'DEVELOPMENT_SELECTION.json').read_text());models={}
    for f,r in source['models'].items():
        baseline=next(c for c in r['candidates'] if c['name'].endswith(':always_reference'))
        feasible=[c for c in r['candidates'] if c['quality_feasible'] and c['gpu_seconds']<=.95*baseline['gpu_seconds']]
        high=max(feasible,key=lambda c:(sum(c['quality'].values())/3,-c['gpu_seconds'])) if feasible else baseline
        models[f]=dict(fastest_quality_feasible=r['selected'],highest_mean_quality_with_at_least5percent_saving=high,selection_used_only_development=True)
    atomic(HERE/'DEVELOPMENT_FRONTIER.json',dict(models=models,primary_objective_unchanged=True,secondary_objective='Maximize the user-requested mean of strict/factual/complete among per-metric-quality-feasible profiles with >=5% generation-cost saving.',confirmation_quality_used=False))
if __name__=='__main__':main()
