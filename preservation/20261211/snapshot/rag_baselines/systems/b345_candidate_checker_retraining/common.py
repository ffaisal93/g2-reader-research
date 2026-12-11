"""Separately fitted checkers and development-only calibration for six designs."""
import hashlib,json,uuid,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b345_candidate_checker_retraining'
BASE=ROOT/'experiments/b324_clean_global_options';PILOT=ROOT/'experiments/b344_check_refine_candidate_pilot'
BASE_MODELS={'q3':('Qwen3-VL-2B-Instruct','Qwen-Qwen3-VL-2B-Instruct',0),'q35':('Qwen3.5-2B','Qwen-Qwen3.5-2B',1)}
VARIANTS={
 'current_jt':dict(initial=['joint','text'],refine='joint',view='vt',arms=['joint','text','refined','fusion']),
 'joint_only':dict(initial=['joint'],refine='joint',view='vt',arms=['joint','refined','fusion']),
 'visual_only':dict(initial=['visual'],refine='visual',view='v',arms=['visual','dr_visual','visual_expert']),
 'visual_text_refinement':dict(initial=['visual'],refine='visual_text',view='vt',arms=['visual','dr_visual_text','fusion']),
 'visual_text_pair':dict(initial=['visual','text'],refine='visual',view='vt',arms=['visual','text','dr_visual','fusion']),
 'three_drafts':dict(initial=['joint','visual','text'],refine='joint',view='vt',arms=['joint','visual','text','refined','fusion'])}
KEYS=['correct','factually_correct','complete'];ALL_ARMS=['joint','text','refined','fusion','visual','dr_visual','dr_visual_text','visual_expert']
MODELS={f+'__'+v:dict(name=info[0],directory=info[1],base=f,index=info[2],old=False,tp=1) for f,info in BASE_MODELS.items() for v in VARIANTS}

def base_family(key):return key.split('__')[0]
def variant(key):return key.split('__')[1]
def spec(key):return VARIANTS[variant(key)]
def arms(key):return spec(key)['arms']
def model_path(key):return ROOT.parent/'models'/MODELS[key]['directory']
def config_path(key):return HERE/'frozen'/(key+'.json')
def policy_path(key):return HERE/'nonexistent_policy'/key

def read(p):
 with Path(p).open() as f:return [json.loads(l) for l in f if l.strip()]
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stem(r):return hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
def prefix_inputs(row,key):
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 user='Question: '+row['question']
 if spec(key)['view']=='vt':user+='\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks'])
 return VISUAL_PRIORITY,user,row['candidate_pages']

def actor(row,family):
 value=json.loads((BASE/'records'/family/stem(row)).read_text())
 for role,anchor in [('refined','joint'),('dr_visual','visual'),('dr_visual_text','visual')]:
  if not value['answers'][role].strip():value['answers'][role]=value['answers'][anchor]
 return value
def viewdata(row,view):return dict(row,policy_chunks=[] if view=='v' else row['policy_chunks'])
