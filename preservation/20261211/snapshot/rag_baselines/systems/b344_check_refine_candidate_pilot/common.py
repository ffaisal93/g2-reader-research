"""Fast, reference-blind candidate-design screen; no new checker fit claims."""
import hashlib,json,uuid,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b344_check_refine_candidate_pilot'
MODELS={'q3':('Qwen3-VL-2B-Instruct','Qwen-Qwen3-VL-2B-Instruct',0),'q35':('Qwen3.5-2B','Qwen-Qwen3.5-2B',1)}
VARIANTS={
 'current_jt':dict(initial=['joint','text'],refine='joint'),
 'joint_only':dict(initial=['joint'],refine='joint'),
 'visual_only':dict(initial=['visual'],refine='visual'),
 'visual_text_refinement':dict(initial=['visual'],refine='visual_text'),
 'visual_text_pair':dict(initial=['visual','text'],refine='visual'),
 'three_drafts':dict(initial=['joint','visual','text'],refine='joint')}
KEYS=['correct','factually_correct','complete'];BATCHES=4

def read(p):
 with Path(p).open() as f:return [json.loads(l) for l in f if l.strip()]
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stem(row):return hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
def model_path(family):return ROOT.parent/'models'/MODELS[family][1]
def choose(initial,answers,scores):
 available=[initial[0]]+[a for a in initial[1:] if answers[a].strip()]
 return max(available,key=lambda a:(scores[answers[a]]['ranking_score'],-initial.index(a)))
def choose_final(available,answers,scores):
 valid=[a for a in available if answers[a].strip()] or [available[0]]
 return max(valid,key=lambda a:(scores[answers[a]]['ranking_score'],-available.index(a)))
