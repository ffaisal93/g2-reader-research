"""Frozen full-suite cached-role evaluation; no benchmark feedback to fitting.

Routing reads only recorded student observations available to the frozen policy.
Reference answers are loaded separately for anonymous grading. Aggregate metrics
remain sealed until the independent source confirmation has completed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, FAMILIES, resolve, known_from_retrieval, sha
from systems.b323_drvt_completion.run import read, atomic
from systems.b138_state_aware_cascade.canonical import key

SOURCE = ROOT / 'experiments/b322_scope_fullbenchmark'
DRVT = ROOT / 'experiments/b323_drvt_completion'
HERE = POLICY / 'benchmark'


def route():
    assert not (HERE / 'ROUTING_COMPLETE.json').exists()
    HERE.mkdir(exist_ok=True)
    frozen = json.loads((POLICY / 'FROZEN.json').read_text())
    protocol = dict(unix=time.time(), policy_sha256=sha(POLICY / 'FROZEN.json'),
        inputs_sha256=sha(SOURCE / 'INPUTS.jsonl'),
        source_reference=str(SOURCE), questions=2271,
        code_sha256=sha(Path(__file__)),
        no_benchmark_outcomes_for_fitting_or_policy_choice=True,
        native_HF_BF16_SDPA_base_QA=True,
        cached_actual_role_outputs_only=True, not_new_end_to_end_student_generation=True,
        routing_has_no_reference_or_primary_label_input=True,
        no_serving_cost_from_cached_stage_replay=True,
        history='This suite was historically inspected; frozen transfer, not an untouched test.',
        reporting='Do not aggregate these grades until fresh confirmation is complete; no policy changes in response to benchmark results.')
    atomic(HERE / 'PROTOCOL.json', protocol)
    rows = read(SOURCE / 'INPUTS.jsonl')
    assert len(rows) == 2271
    routing = {}
    for family in FAMILIES:
        old_config = json.loads((SOURCE / 'frozen' / (family + '.json')).read_text())
        new_config = json.loads((POLICY / 'frozen' / (family + '.json')).read_text())
        # The full-suite snapshot adds descriptive names/dependency notes to
        # the exact original configuration. All operational fields and its
        # recorded original-file SHA must still match, without exceptions.
        assert old_config['original_frozen_config_sha256'] == sha(POLICY / 'frozen' / (family + '.json'))
        assert all(old_config.get(k) == v for k, v in new_config.items())
        assert set(old_config) - set(new_config) <= {
            'original_frozen_config', 'original_frozen_config_sha256',
            'name', 'formal_name', 'execution_dependency'}
        policy = json.loads((POLICY / 'frozen' / (family + '_policy.json')).read_text())
        counts = {'keep':0, 'visual':0, 'fusion':0, 'empty_guard':0}
        for row in rows:
            stem = hashlib.sha256(row['id'].encode()).hexdigest() + '.json'
            source_path = SOURCE / 'records' / family / stem
            value = json.loads(source_path.read_text())
            assert value['complete'] and value['answers']['scope'] == value['modes']['adaptive']['answer']
            available = known_from_retrieval(policy['tree'], row)
            actual = value['modes']['adaptive']
            score = actual['scores'][str(actual['route'])]
            available[19] = score['ranking_score']
            action = resolve(policy['tree'], available)
            assert action in [0,1,2]
            scope_answer = value['answers']['scope']
            if action == 0:
                answer = scope_answer
            elif action == 1:
                from systems.b104_visdom_reader.run_visdom import extract_sections
                # Prefer the actual strong fusion execution's own visual prefix
                # on its timed panel; elsewhere the common quality-only reader.
                if 'fusion1000' in value['modes']:
                    raw = next(t['answer'] for t in value['modes']['fusion1000']['trace'] if t['stage']=='visdom_visual')
                else:
                    raw = value['stages']['visdom_visual']['answer']
                answer = extract_sections(raw)['Answer'].strip()
            else:
                answer = value['answers']['fusion1000']
            guard = action != 0 and not answer.strip()
            if guard:
                answer = scope_answer
            counts[['keep','visual','fusion'][action]] += 1
            counts['empty_guard'] += int(guard)
            drvt = json.loads((DRVT / 'records' / family / stem).read_text())
            assert drvt['complete']
            answers = dict(compiled=answer, scope=scope_answer, fusion=value['answers']['fusion1000'],
                dr_visual=value['answers']['b116_visual'], dr_visual_text=drvt['answer'],
                visual_rag=value['answers']['visual_rag'], text_rag=value['answers']['text_rag'])
            atomic(HERE / 'records' / family / stem, dict(id=row['id'], family=family,
                dataset=row['dataset'], action=action, empty_fallback_guard=guard,
                answers=answers, complete=True,
                source_record_sha256=sha(source_path), no_quality_labels_seen_for_routing=True))
        routing[family] = counts
    atomic(HERE / 'ROUTING_COMPLETE.json', dict(groups=6813, routing_counts=routing,
        policy_unchanged=True, no_primary_labels_loaded=True,
        fixed_policy_sha256=sha(POLICY / 'FROZEN.json')))
    print(json.dumps(dict(routed_groups=6813, routing_counts=routing)), flush=True)


def prepare():
    assert (HERE / 'ROUTING_COMPLETE.json').exists()
    from systems.b294_matched_fusion_control.grade import judge_module
    mod = judge_module()
    gold = {r['question_id']:r for r in read(SOURCE / 'DIAGNOSTIC.jsonl')}
    requests, mapping = {}, {}
    for family in FAMILIES:
        for path in (HERE / 'records' / family).glob('*.json'):
            value = json.loads(path.read_text())
            reference = gold[value['id']]
            for arm, text in value['answers'].items():
                uid = key(value['id'], text)
                requests[uid] = dict(uid=uid,id=value['id'],question=reference['question'],reference=reference['reference_answer'],draft=text)
                mapping[family+'::'+arm+'::'+value['id']] = uid
    folder = HERE / 'teacher/primary'
    folder.mkdir(parents=True,exist_ok=True)
    reused = empty = 0
    for uid, row in requests.items():
        target = folder / (uid+'.json')
        if target.exists():
            continue
        if not row['draft'].strip():
            atomic(target,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False),deterministic_empty=True))
            empty += 1
            continue
        prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+row['reference']+'\nCandidate:\n'+row['draft']
        expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
        for bank in [SOURCE,DRVT]:
            previous=bank/'teacher/primary'/(uid+'.json')
            if previous.exists() and json.loads(previous.read_text()).get('prompt_sha256')==expected:
                os.link(previous,target)
                reused += 1
                break
    def write(path, rows):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']))
    write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/PRIMARY_MAP.json',mapping)
    missing=sum(not (folder/(uid+'.json')).exists() for uid in requests)
    atomic(HERE/'teacher/PREPARATION.json',dict(groups=6813,unique=len(requests),new_exact_prompt_reuse=reused,
        deterministic_empty=empty,missing=missing,anonymous=True,metrics_not_aggregated=True))
    print(json.dumps(dict(unique=len(requests),reused=reused,missing=missing)),flush=True)


def judge(a):
    import systems.b296_actual_expert_training.primary as base
    base.HERE=HERE
    actual_end=float(os.environ.get('SLURM_JOB_END_TIME','inf'))
    original=os.environ.get('SLURM_JOB_END_TIME')
    os.environ['SLURM_JOB_END_TIME']=str(actual_end-165)
    try:
        base.judge(a)
    finally:
        if original is None:
            os.environ.pop('SLURM_JOB_END_TIME',None)
        else:
            os.environ['SLURM_JOB_END_TIME']=original


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['route','prepare','judge'])
    parser.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions')
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--num-shards',type=int,default=1)
    a=parser.parse_args()
    route() if a.phase=='route' else prepare() if a.phase=='prepare' else judge(a)
