"""Corpus-wide offline graph; source-pool-filtered online retrieval."""
import hashlib, json, os, time, uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/b340_global_content_graph'
ORIGINAL=ROOT/'experiments/b337_g2_qwen3vl32b'
DEPENDENCY=ROOT/'experiments/b338_g2_author_qwen3vl32b'
FAMILY='q3vl_32b'; BATCHES=48; WORKERS=4; PASSES=3

def read(path):
    with Path(path).open() as stream:return [json.loads(l) for l in stream if l.strip()]
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False)+'\n');tmp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stem(row):return hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
def dstem(row):return hashlib.sha256((row['dataset']+'::'+row['document']).encode()).hexdigest()+'.json'
def graph_dir(iteration):return HERE/'graph'/str(iteration)
def part(iteration,index):return HERE/'node_parts'/str(iteration)/(str(index)+'.json')
def deadline():return time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-240

def restricted_indices(nodes,dataset,documents):
    allowed=set(documents)
    return [i for i,n in enumerate(nodes) if n['dataset']==dataset and n['document'] in allowed]

def restricted_links(nodes,indices):
    mapping={global_id:local for local,global_id in enumerate(indices)}
    return [[mapping[j] for j in nodes[i]['links'] if j in mapping and j!=i] for i in indices]
