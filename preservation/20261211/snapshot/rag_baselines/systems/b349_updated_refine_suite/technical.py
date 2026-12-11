"""Before benchmark collection, match real checker scores to saved FIT features."""
import numpy as np
from systems.b349_updated_refine_suite.common import *


def validate(pair,f):
 import torch
 from scipy.special import expit
 from systems.b349_updated_refine_suite.critic import source_state
 from systems.b324_clean_global_options.postfit import observed_features
 row=inputs(f)[0];a=actor(row,f);config=pair.config
 meta=json.loads((HERE/'features'/f/stem(row)).read_text())
 z=np.load((HERE/'features'/f/stem(row)).with_suffix('.npz'))[config['feature']]
 absolute=torch.load(config['absolute_head'],map_location='cpu',weights_only=True)
 ranking=torch.load(config['ranking_head'],map_location='cpu',weights_only=True)
 aw,ab=absolute['weight'].numpy(),absolute['bias'].numpy();rw,rb=ranking['weight'].numpy(),ranking['bias'].numpy()
 state=source_state(pair.root,pair.adapted,row,f);scores={};hidden={};errors={}
 for role in ['visual','text','dr_visual']:
  body=a['answers'][role]
  if body not in scores:
   v=pair.verify(state,row['question'],body,'technical_public_parity');hidden[body]=v.pop('hidden');scores[body]=v
  h=np.asarray(z[meta['arm_indices'][role]],dtype=np.float64)
  errors[role]=dict(probability_linf=float(np.max(np.abs(expit(h@aw.T+ab)-scores[body]['quality_probabilities']))),
      ranking_absolute=abs(float(np.mean(h@rw.T+rb))-scores[body]['ranking_score']))
 del state
 assert max(max(v.values()) for v in errors.values())<1e-4,errors
 alias={'joint':'visual','text':'text','refined':'dr_visual'};translated={k:a['answers'][v] for k,v in alias.items()}
 selected,expanded,x=observed_features(row,translated,lambda arm:(scores[a['answers'][alias[arm]]]['quality_probabilities'],scores[a['answers'][alias[arm]]]['ranking_score']),lambda arm:hidden[a['answers'][alias[arm]]],config['threshold'])
 observation=next(o for o in json.loads((HERE/'data'/(f+'_POLICY_OBSERVATIONS.json')).read_text()) if o['id']==row['id'])
 feature_error=float(np.max(np.abs(x-observation['x'])))
 assert feature_error<1e-4 and alias[selected]==observation['selected'] and expanded==observation['expanded'],(feature_error,selected,expanded)
 atomic(HERE/'technical'/(f+'.json'),dict(passed=True,question=row['id'],public_fit_only=True,score_errors=errors,
      feature_linf=feature_error,selected=alias[selected],expanded=expanded,config_sha256=sha(config_path(f))))
