"""Offline request replay against the original policy collector; no GPU calls."""
import ast
import tempfile
from types import SimpleNamespace
from systems.b357_original_matched.common import *


def main():
    from systems.b183_joint_cheap_control.run import BASE as TEXT, VISUAL_PRIORITY
    from systems.b138_state_aware_cascade import runner
    from systems.b324_clean_global_options import run as original
    from systems.b357_original_matched import generate as new
    import systems.b125_b108_all_b47.run as bm
    saved=json.loads((BASE/'PROMPTS.json').read_text())
    assert saved['joint']==VISUAL_PRIORITY and saved['text']==TEXT
    public={r['question_id']:r for r in read(BASE/'PUBLIC_GOLD.jsonl')}
    refs=read(ROOT/'experiments/b296_actual_expert_training/teacher/source_inputs.jsonl')
    for row in refs:
        if row['id'] in public:
            assert row['reference']==public[row['id']]['reference_answer']
    calls=[]
    class Reader:
        def __init__(self,*args,**kwargs):pass
        def generate(self,system,user,pages=None,cap=512):
            calls.append(dict(system=system,user=user,pages=pages,cap=cap))
            # Distinct outputs expose any accidental difference in call order.
            return [dict(answer='mock output '+str(len(calls)),max_tokens=cap,
                         generation_gpu_seconds=1.,output_tokens=4)]
    class BM25:
        def __init__(self,*args):pass
        def retrieve(self,query):return []
    oldreader=runner.Reader;oldbm=bm.BM25;oldhere=original.HERE
    oldnewhere=new.HERE;oldfactory=new.reader_for;oldrows=new.policy_rows
    audited=[]
    try:
        runner.Reader=Reader;bm.BM25=BM25;new.reader_for=Reader
        for split in ['fit','cal']:
            row=next(r for r in policy_rows() if r['split']==split)
            with tempfile.TemporaryDirectory(prefix='b357_audit_') as d:
                d=Path(d);src=d/'old';dst=d/'new';src.mkdir();dst.mkdir()
                for folder in ['bank','locks']:(dst/folder).mkdir()
                (src/'INPUTS.jsonl').write_text(json.dumps(row)+'\n')
                (src/'PROMPTS.json').write_bytes((BASE/'PROMPTS.json').read_bytes())
                (src/'corpus').symlink_to(ROOT/'experiments/b324_clean_global_options/corpus')
                atomic(src/'MANIFEST.json',dict(input_sha256=sha(src/'INPUTS.jsonl'),
                    prompts_sha256=sha(src/'PROMPTS.json'),corpus_sha256={
                    split:sha(src/'corpus'/split/'all/chunks.jsonl')}))
                original.HERE=src;calls.clear()
                original.generate(SimpleNamespace(smoke=False,shard_index=0,family='audit',model='mock'))
                expected=list(calls);calls.clear();new.HERE=dst;new.policy_rows=lambda:[row]
                new.main(SimpleNamespace(phase='policy_generate',smoke=False,batch=0,batches=1,worker=0,workers=1))
                assert calls==expected,('Prompt/cap/order mismatch',split)
                old=json.loads(next((src/'records/audit').glob('*.json')).read_text())
                actual=json.loads((dst/'policy'/stem(row)).read_text())
                assert old['answers']==actual['answers']
                audited.append(dict(split=split,requests=len(calls),requests_and_parsed_answers_identical=True))
    finally:
        runner.Reader=oldreader;bm.BM25=oldbm;original.HERE=oldhere
        new.HERE=oldnewhere;new.reader_for=oldfactory;new.policy_rows=oldrows
    for p in (ROOT/'systems/b357_original_matched').glob('*.py'):ast.parse(p.read_text())
    atomic(BASE/'EXECUTION_AUDIT.json',dict(passed=True,original_collector_replay=audited,
        original_fit_references_matched=True,original_joint_text_system_prompts_matched=True,
        no_model_calls=True,code_sha256={p.name:sha(p) for p in (ROOT/'systems/b357_original_matched').glob('*.py')}))
    print('Original collector request/answer replay and reference audit passed',flush=True)


if __name__=='__main__':main()
