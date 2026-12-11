"""Same frozen cohort, generators and policies; one common warm answer-stage clock."""
import json,hashlib,uuid
from pathlib import Path
from systems.b339_complete_model_suite.common import ROOT,MODELS,model_path,config_path,policy_path,read,sha,stem
HERE=ROOT/'experiments/b361_matched_all_method_timing'
METHODS=['visual_rag','text_rag','joint','visdom','g2_reader','dr_v','dr_vt','check_refine','adaptive_refine']
BATCHES=dict(q3=3,q35=5,q35_4b=4,gemma4_e4b=4,q3vl_32b=9)
GRAPHS=dict(q3='b341_global_qwen3_2b',q35='b342_global_qwen35_2b',q35_4b='b358_global_qwen35_4b',gemma4_e4b='b343_global_gemma4_e4b',q3vl_32b='b340_global_content_graph')
LABELS=dict(zip(METHODS,['Visual RAG','Textual RAG','Joint RAG','Modality fusion','G2-Reader','DR-V','DR-VT','Check-and-Refine','Adaptive-Refine']))
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False)+'\n');t.replace(p)
def workers(f):return 8//(2*MODELS[f]['tp'])
def assigned(f,b,w=None):
 rows=read(HERE/'INPUTS.jsonl');n=workers(f)
 return [r for j in (range(n) if w is None else [w]) for r in rows[b*n+j::BATCHES[f]*n]]
