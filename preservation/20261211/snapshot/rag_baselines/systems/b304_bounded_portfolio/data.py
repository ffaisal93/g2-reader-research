"""Offline full-information observations. Actor outcomes never enter act()."""
import hashlib,json
from pathlib import Path
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read
HEADS=ROOT/'experiments/b297_expert_readout_repair';EXTRA=ROOT/'experiments/b298_expanded_source_calibration';ACTORS=ROOT/'experiments/b286_representative_training_actors';CONTROL=ROOT/'experiments/b288_full_reference_controls';FUSION=ROOT/'experiments/b294_matched_fusion_control';BANK=ROOT/'experiments/b194_joint_reuse_value';OLD=ROOT/'experiments/b282_frozen_source_pool_check';NATURAL=ROOT/'experiments/b301_same_pass_forecast_state';FIT=ROOT/'experiments/b296_actual_expert_training'
ARMS=['joint','text','refined','fusion'];METRICS=['correct','factually_correct','complete']
def load(p):return json.loads(p.read_text())
def flags(folder,uid):return [int(load(folder/(uid+'.json'))['judge'][k]) for k in METRICS]
def tokens(v):return int(v['output_tokens'])
def observations(family):
 split=load(ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json');am=load(ACTORS/'teacher/MAP.json');rm=load(CONTROL/'MAP.json');fm=load(FUSION/'teacher/MAP.json');em=load(EXTRA/'teacher/MAP.json');out=[]
 rows=[r for r in read(HEADS/'inputs'/(family+'.jsonl')) if r['split']=='validation']+read(EXTRA/'inputs'/(family+'.jsonl'))
 for i,r in enumerate(rows):
  q=r['id'];stem=hashlib.sha256(q.encode()).hexdigest();filename=stem+'.json'
  if i<128:
   a=load(ACTORS/'records'/family/filename);ref=load(CONTROL/'records'/family/filename);f=load(FUSION/'records'/family/filename);meta=load(HEADS/'features'/family/filename);fp=HEADS/'features'/family/(stem+'.npz');answers=r['answers'];quality=[flags(ACTORS/'teacher/primary',am[family+'::'+arm+'::'+q]) for arm in ['joint','text']]+[flags(ACTORS/'teacher/primary',rm[family+'::'+q]),flags(FUSION/'teacher/primary',fm[family+'::'+q])];joint=a['arms']['joint'];text=a['arms']['text'];plan=ref['stages'];fusion=f['stages'];part='selection' if q in split['selection_ids'] else 'check'
  else:
   v=load(EXTRA/'records'/family/filename);assert v['complete'];meta=v;fp=EXTRA/'records'/family/(stem+'.npz');answers=v['answers'];quality=[flags(EXTRA/'teacher/primary',em[family+'::'+arm+'::'+q]) for arm in ARMS];fusion=v['stages'];part='extra_calibration'
   if r['source_pool']=='fit':
    a=load(ACTORS/'records'/family/filename);joint=a['arms']['joint'];text=a['arms']['text']
    if family in ['q3','q35']:plan=load(BANK/'states/fit'/family/filename)['stages']
    else:plan={k:v['stages']['plan_'+k] for k in ['search','locate','ground','solve']}
   else:
    old=load(OLD/'records'/family/filename);text=old['stages']['text']
    if family in ['q3','q35']:
     b=load(BANK/'states/calibration'/family/filename);joint=b['generation'];plan=b['stages']
    else:joint=old['stages']['priority'];plan=old['stages']
  z=np.load(fp);h={key:np.asarray([z[key][meta['arm_indices'][arm]] for arm in ARMS]) for key in ['adapted','frozen']};nat=load(NATURAL/'features'/family/filename);npz=NATURAL/'features'/family/(stem+'.npz');assert nat['feature_file_sha256']==hashlib.sha256(npz.read_bytes()).hexdigest();generation=np.load(npz)['hidden']
  work=dict(joint=tokens(joint),search=tokens(plan['search']),text=tokens(text),refined=sum(tokens(plan[k]) for k in ['locate','ground','solve']),fusion=sum(tokens(fusion[k]) for k in ['visual','text','fusion']))
  out.append(dict(id=q,question=r['question'],subset=part,native=r['curriculum']!='human_chart_train',source_group_id=r['source_group_id'],answers=[answers[a] for a in ARMS],quality=np.array(quality),source_features=h,generation_state=generation,work=work))
 assert len(out)==198;return out

def fit_work(family):
 blocked=set(load(FIT/'teacher/WITHHELD_QUESTIONS.json')['ids']);rows=[r for r in read(HEADS/'inputs'/(family+'.jsonl')) if r['split']=='fit' and r['id'] not in blocked];values=[]
 for r in rows:
  stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';v=load(FIT/'records'/family/stem);a=load(ACTORS/'records'/family/stem);p=v['planning_stages'];f=v['fusion_stages'];values.append([tokens(a['arms']['text']),sum(tokens(p[k]) for k in ['locate','ground','solve']),sum(tokens(f[k]) for k in ['visual','text','fusion'])])
 assert len(values)==234;return np.mean(values,axis=0)
