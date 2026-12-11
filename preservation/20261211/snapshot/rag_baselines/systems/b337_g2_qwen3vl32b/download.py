"""Pinned official checkpoint download; no remote Python code is executed."""
from pathlib import Path
import json,time
from huggingface_hub import snapshot_download,HfApi
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b337_g2_qwen3vl32b'
def main():
 p=json.loads((HERE/'RUN_PROTOCOL.json').read_text());target=Path(p['model_path']);revision=p['revision']
 snapshot_download(p['model'],revision=revision,local_dir=str(target),allow_patterns=['*.json','*.txt','*.safetensors'],max_workers=8)
 info=HfApi().model_info(p['model'],revision=revision,files_metadata=True);expected=[f for f in info.siblings if f.rfilename.endswith(('.json','.txt','.safetensors'))]
 for f in expected:assert (target/f.rfilename).is_file() and (target/f.rfilename).stat().st_size==f.size,f.rfilename
 value=dict(complete=True,model=p['model'],revision=revision,files=len(expected),bytes=sum(f.size for f in expected),target=str(target),unix=time.time())
 (HERE/'MODEL_READY.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)
if __name__=='__main__':main()
