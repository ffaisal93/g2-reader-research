"""Updated V/T Check-and-Refine and six-route policies; prior studies immutable."""
import hashlib,json,time,uuid
from pathlib import Path
from functools import lru_cache
from systems.b339_complete_model_suite.common import MODELS as ORIGINAL_MODELS
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/b349_updated_refine_suite'
BASE=HERE
MODELS={f:dict(v,old=False) for f,v in ORIGINAL_MODELS.items()}
BASE_MODELS={f:(v['name'],v['directory'],v['index']) for f,v in MODELS.items()}
NEW=['gemma4_e4b','q35_4b','q3vl_32b']
REUSED=['q3','q35']
VARIANT='visual_text_pair'
ROLES=['visual','text','dr_visual','fusion']
ALL_ARMS=ROLES
ACTIONS=['keep','visual_draft','textual_draft','fusion','dr_v','dr_vt']
KEYS=['correct','factually_correct','complete']

def read(p):
 with Path(p).open() as stream:return [json.loads(l) for l in stream if l.strip()]
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stem(r):return hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
def model_path(f):return ROOT.parent/'models'/MODELS[f]['directory']
def config_path(f):return HERE/'frozen'/(f+'.json')
def policy_path(f):return HERE/'frozen'/(f+'_policy.json')
def base_family(f):return f
def variant(f):return VARIANT
def spec(f):return dict(initial=['visual','text'],refine='visual',view='vt',arms=ROLES)
def arms(f):return ROLES
def input_path(f):return HERE/('DEVELOPMENT_INPUTS_'+f+'.jsonl')
@lru_cache(maxsize=None)
def inputs(f):return read(input_path(f))
@lru_cache(maxsize=None)
def benchmark_rows():return read(HERE/'INPUTS.jsonl')
def actor(r,f):
 folder=ROOT/'experiments'/('b339_complete_model_suite/dev' if f in ['q35_4b','q3vl_32b'] else 'b324_clean_global_options/records')/f
 a=json.loads((folder/stem(r)).read_text());assert a['complete']
 a['original_answers']=dict(a['answers'])
 for name,anchor in [('refined','joint'),('dr_visual','visual'),('dr_visual_text','visual')]:
  if not a['answers'][name].strip():a['answers'][name]=a['answers'][anchor]
 return a
def prefix_inputs(r,f):
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 return VISUAL_PRIORITY,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages']
def viewdata(r,view):return r
