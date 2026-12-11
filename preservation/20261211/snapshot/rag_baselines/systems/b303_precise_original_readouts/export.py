"""Re-export immutable original coefficients in FP64 without refitting."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b297_expert_readout_repair.features import CRITIC

def main():
 old=ROOT/'experiments/b297_expert_readout_repair';out=ROOT/'experiments/b303_precise_original_readouts';out.mkdir(exist_ok=True)
 for name in ['inputs','features']:
  if not (out/name).exists():(out/name).symlink_to(old/name,target_is_directory=True)
 audit={}
 for family in ['q3','q35','gemma4_e4b']:
  base=torch.load(CRITIC/'training'/family/'quality_head.pt',map_location='cpu',weights_only=True)
  w=base['weight'].double().numpy();b=base['bias'].double().numpy();variants=[]
  for p in (old/'training'/family).glob('*_source.json'):
   d=json.loads(p.read_text());name=p.stem;feature=d['feature'];co=np.array([h['coef'] for h in d['heads']])/d['scale'];bias=np.array([h['intercept'] for h in d['heads']])-co@np.array(d['center'])
   if feature=='affine':weight=co@w;bias=bias+co@b
   else:weight=co
   folder=out/'training'/family;folder.mkdir(parents=True,exist_ok=True)
   export={'weight':torch.tensor(weight,dtype=torch.float64),'bias':torch.tensor(bias,dtype=torch.float64)};torch.save(export,folder/(name+'_head.pt'));atomic(folder/p.name,d)
   preds=[]
   for row in read(old/'inputs'/(family+'.jsonl')):
    if row['split']=='fit':continue
    stem=hashlib.sha256(row['id'].encode()).hexdigest();meta=json.loads((old/'features'/family/(stem+'.json')).read_text());fp=old/'features'/family/(stem+'.npz');assert hashlib.sha256(fp.read_bytes()).hexdigest()==meta['feature_file_sha256'];z=np.load(fp)
    h=torch.tensor(z['frozen' if feature=='frozen' else 'adapted'],dtype=torch.float64);prob=torch.sigmoid(torch.nn.functional.linear(h,export['weight'],export['bias'])).numpy()
    preds.append(dict(id=row['id'],probabilities={a:prob[meta['arm_indices'][a]].tolist() for a in ['joint','text','refined','fusion']},curriculum=row['curriculum'],source_group_id=row['source_group_id']))
   write(out/'predictions'/family/(name+'.jsonl'),preds);variants.append(name);audit[family+'/'+name]=dict(original_coefficients_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),dtype='torch.float64',no_refitting=True)
  assert len(variants)==3
  atomic(out/'training'/family/'COMPLETE.json',dict(variants=variants,no_refitting=True))
 atomic(out/'EXPORT_AUDIT.json',dict(heads=audit,only_export_precision_changed=True,qa_transformers_unchanged=True))
 from systems.b302_consistent_source_repair.calibrate import run
 run(out)
if __name__=='__main__':main()
