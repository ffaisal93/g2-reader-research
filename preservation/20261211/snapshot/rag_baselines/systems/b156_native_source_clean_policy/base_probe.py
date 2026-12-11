"""Label-free native calibration forwards, pipelined with the offline teacher."""
import argparse,hashlib,json,os
from systems.b156_native_source_clean_policy.reserve import HERE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b156_native_source_clean_policy.train import encoded,probability
from systems.b156_native_source_clean_policy.policy import SYSTEM,user
from systems.b138_state_aware_cascade.runner import Reader

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);a=p.parse_args()
    rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'))
    generated={r['id']:r for r in read(HERE/'splits/calibration/generation.jsonl')};rows=[]
    for bank in ['prefix']+(['prefix_text'] if a.family!='q35' else []):
        paths=sorted((HERE/bank/'calibration'/a.family).glob('*.json'));assert len(paths)==128
        for path in paths:
            r=json.loads(path.read_text());root=r['prefix'];source=generated[r['id']]
            rows.append(dict(id=root+'::'+r['id'],question=r['question'],draft=r['draft'],
                policy_chunks=source['original_chunks' if root=='text' else 'policy_chunks']))
    local=rows[rank::world];out=HERE/'calibration_base'/a.family
    pending=[r for r in local if not (out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not pending:return
    reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=4)
    for row in pending:
        value=probability(reader,encoded(reader,row)) if row['draft'].strip() else dict(probability_A=0.,AB_mass=0.,gpu_seconds=0.,wall_seconds=0.,input_tokens=0,skipped_empty_draft=True)
        dest=out/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
        atomic(dest,dict(id=row['id'],family=a.family,eligible=bool(row['draft'].strip()),policy=value,
            policy_input_sha256=hashlib.sha256((SYSTEM+'\n'+user(row)).encode()).hexdigest(),
            weights_updated=False,teacher_labels_used=False,reference_or_full_answer_used_in_forward=False))
        print(json.dumps(dict(id=row['id'],family=a.family,untrained_control_only=True)),flush=True)

if __name__=='__main__':main()
