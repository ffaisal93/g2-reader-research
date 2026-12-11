"""Instruction-backbone comparison pilot; own source-clean FIT data only."""
import hashlib,json,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');BANK=ROOT/'experiments/b191_joint_first_value';SOURCE=ROOT/'experiments/b156_native_source_clean_policy';HERE=ROOT/'experiments/b200_instruct_comparison'
KEYS=['correct','factually_correct','complete']
SYSTEM='Choose the answer that is correct, supported by the retrieved passages, and fully answers the question. Neither candidate is a trusted reference. Prefer the current draft when a refinement has no established benefit. Reply only A or B.'

def rows(path):
    with path.open() as stream:return [json.loads(line) for line in stream if line.strip()]

def user(row,a,b,reverse):
    texts=[];seen=set()
    for c in row['policy_chunks']+row['original_chunks']:
        if c['chunk_id'] not in seen:texts.append(c['text'][:600]);seen.add(c['chunk_id'])
    return 'Question: '+row['question'][:1500]+'\nCurrent draft is candidate '+('B' if reverse else 'A')+'.\nCandidate A:\n'+(b if reverse else a)[:3500]+'\nCandidate B:\n'+(a if reverse else b)[:3500]+'\nRetrieved supporting passages:\n'+'\n\n'.join(texts[:10])

def main():
    mapping=json.loads((BANK/'teacher/MAP.json').read_text());audit={}
    for family in ['q3','q35']:
        source={r['id']:r for r in rows(SOURCE/'splits/fit/generation.jsonl')};train=[];counts={'prefer_joint':0,'prefer_full':0,'identical_skipped':0}
        for p in sorted((BANK/'states/fit'/family).glob('*.json')):
            r=json.loads(p.read_text());a=r['joint_answer'];b=r['reference_answer'];g=[]
            if a.strip()==b.strip() or not b.strip():counts['identical_skipped']+=1;continue
            for arm in ['joint','full']:
                uid=mapping['fit::'+family+'::'+arm+'::'+r['id']];v=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];g.append([int(v[k]) for k in KEYS])
            full=sum(g[1])>sum(g[0]);counts['prefer_full' if full else 'prefer_joint']+=1
            for rev in [False,True]:
                target='A' if (full and rev) or (not full and not rev) else 'B'
                train.append(dict(id=r['id'],source_group_id=r['source_group_id'],reverse=rev,grades=g,
                    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(source[r['id']],a,b,rev)),dict(role='assistant',content=target)]))
        path=HERE/'data'/(family+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in train));audit[family]=dict(**counts,order_augmented_examples=len(train),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (HERE/'PROTOCOL.json').write_text(json.dumps(dict(created_unix=time.time(),families=audit,backbones='Public frozen Qwen3-VL-2B and Qwen3.5-2B; no historical B47/B98 weights',purpose='Learn a short comparator using an instruction-capable prior after the non-instruction encoder failed.',epoch=1,lora_rank=16,learning_rate=5e-5,all_language_attention_and_DeltaNet_gate_targets=True,thinking=False,confirmation_loaded=False,online_teacher=False,training_references_never_in_model_input=True,screen_only=True),indent=2)+'\n');print(json.dumps(audit))

if __name__=='__main__':main()
