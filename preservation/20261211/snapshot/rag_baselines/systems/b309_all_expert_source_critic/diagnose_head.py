"""Direct trained-head control; all observed actors, no cost claim."""
import argparse,json
import numpy as np
import torch
from systems.b309_all_expert_source_critic.data import HERE,ARMS
from systems.b311_all_expert_role_readouts.run import observations
from systems.b156_native_source_clean_policy.native import atomic

def main(family):
 rows=observations(family);cal=np.array([r['subset']!='check' for r in rows]);head=torch.load(HERE/'training'/family/'quality_head.pt',weights_only=True);x=np.array([r['source_features']['adapted'] for r in rows]);p=torch.sigmoid(torch.nn.functional.linear(torch.tensor(x,dtype=head['weight'].dtype),head['weight'],head['bias'])).numpy();y=np.array([r['quality'] for r in rows]);profiles={}
 for name,u in [('minimum',p.min(2)),('mean',p.mean(2))]:
  for i,r in enumerate(rows):
   for k in range(4):
    if not r['answers'][k].strip():u[i,k]=-np.inf
  choice=np.argmax(u,1);v=y[np.arange(len(rows)),choice];profiles[name]=dict(calibration=v[cal].sum(0).tolist(),development_check=v[~cal].sum(0).tolist())
 chosen=max(profiles,key=lambda k:(sum(profiles[k]['calibration']),profiles[k]['calibration'][0],k));result=dict(family=family,profiles=profiles,chosen_on_calibration=chosen,controls={a:y[~cal,k].sum(0).tolist() for k,a in enumerate(ARMS)},all_four_actors_observed=True,no_cost_or_confirmation_claim=True);atomic(HERE/'direct_head_diagnosis'/(family+'.json'),result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
