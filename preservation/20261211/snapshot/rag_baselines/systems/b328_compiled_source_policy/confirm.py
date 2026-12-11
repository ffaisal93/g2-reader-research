"""Fresh source-held actual quality and paired warm execution controls."""
import argparse
import hashlib
import json
import os
import random
import socket
import time

from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, FAMILIES, sha
from systems.b328_compiled_source_policy.fresh import HERE
from systems.b323_drvt_completion.run import read, atomic

MODES = ['scope', 'compiled', 'eager', 'fusion', 'dr_visual', 'dr_visual_text', 'visual_rag', 'text_rag']


def prepare():
    assert (POLICY / 'technical/PASSED.json').exists()
    assert not (HERE / 'COLLECTION_PROTOCOL.json').exists()
    source = json.loads((HERE / 'INPUT_PROTOCOL.json').read_text())
    assert sha(POLICY / 'FROZEN.json') == source['policy_sha256']
    rows = read(HERE / 'INPUTS.jsonl')
    assert len(rows) == 48 and all('reference_answer' not in r and 'answers' not in r for r in rows)
    transitive = [ROOT / name for name in [
        'systems/b319_lazy_search_serving/serve.py', 'systems/b317_shared_adaptive_serving/serve.py',
        'systems/b293_late_source_comparison/serve.py', 'systems/b138_state_aware_cascade/runner.py',
        'systems/b292_trained_source_critic/core.py', 'systems/b292_trained_source_critic/data.py',
        'systems/b276_unanchored_cached_choice/run.py', 'systems/b277_cached_source_fusion/run.py',
        'systems/b324_clean_global_options/postfit.py', 'systems/b104_visdom_reader/run_visdom.py',
        'systems/b138_state_aware_cascade/rollout.py', 'experiments/b121_b116_component_matrix/PROMPT.txt']]
    transitive += list((ROOT / 'systems/b328_compiled_source_policy').glob('*.py'))
    transitive += list((POLICY / 'frontier').glob('*'))
    atomic(HERE / 'COLLECTION_PROTOCOL.json', dict(unix=time.time(), inputs_sha256=sha(HERE / 'INPUTS.jsonl'),
        frozen_policy_sha256=sha(POLICY / 'FROZEN.json'), modes=MODES,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in transitive if p.is_file()},
        model_selection_and_threshold_changes_forbidden=True,
        counterbalance='Fixed question/model hash randomizes all8 measured algorithms per case.',
        warmup='Untimed Scope/fusion/DR-V/DR-VT on this exact input before measurement. Covers per-input shapes; records acquisition work separately. Does not update weights or consult references.',
        timing='Every compared method executes on the same host, allocation and two warmed resident model replicas. Incomplete timing windows are archived and repeated in full, never joined across hosts.',
        eager_control='Same learned policy, but SCOPE runs before the predicate; its output must match compiled execution byte for byte.',
        strong_controls='Actual parallel fixed fusion1000, original visual-draft DR-V and DR-VT, plus visual/text RAG and original SCOPE. No substitute J-draft timing reference.',
        source_inputs_limit=source,
        decision='Transfer check: report all3 metrics versus original SCOPE and every strong fixed control without retuning. Full historical-suite results are separate frozen transfer, not an untouched test.',
        cost='Sum measured CUDA intervals and actual wall time; charge all critic/cache/fallback work. Cold loading and explicit warmup excluded; not energy, throughput or provisioned GPU-hours.',
        no_verified_success_yet=True))
    if not (HERE / 'DIAGNOSTIC.jsonl').exists():
        (HERE / 'DIAGNOSTIC.jsonl').symlink_to(HERE / 'diagnostic.jsonl')
    (HERE / 'teacher/primary').mkdir(parents=True, exist_ok=True)
    atomic(HERE / 'WORKFLOW_STATE.json', dict(collect_jobs=[], grade_jobs=[], phase='frozen_actual_confirmation', counts={}))


def collect(a):
    from systems.b328_compiled_source_policy.serve import Pair
    from systems.b138_state_aware_cascade.runner import DIRECT
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    from systems.b104_visdom_reader.run_visdom import extract_sections
    import systems.b125_b108_all_b47.run as bm
    protocol = json.loads((HERE / 'COLLECTION_PROTOCOL.json').read_text())
    assert sha(HERE / 'INPUTS.jsonl') == protocol['inputs_sha256']
    assert sha(POLICY / 'FROZEN.json') == protocol['frozen_policy_sha256']
    for path, fingerprint in protocol['code_sha256'].items():
        assert sha(ROOT / path) == fingerprint, ('Unrecorded confirmation code change', path)
    rows = read(HERE / 'INPUTS.jsonl')
    family = FAMILIES[a.task % 3]
    node = a.task // 3
    row = rows[4 * node + a.worker]
    path = HERE / 'records' / family / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json')
    identity = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    previous = json.loads(path.read_text()) if path.exists() else dict(id=row['id'], family=family,
        input_sha256=identity, complete=False, answers={}, modes={})
    assert previous['input_sha256'] == identity
    if previous['complete']:
        return
    if previous.get('modes'):
        previous.setdefault('interrupted_acquisitions', []).append(dict(modes=previous.pop('modes'),
            host=previous.get('host'), job=previous.get('job'), warmup=previous.get('warmup')))
    previous.update(modes={}, host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'))
    bm.CHUNKS = HERE / 'corpus'
    index = bm.BM25('all')
    pair = Pair(family, a.model, retriever=index.retrieve)
    online = {k:row[k] for k in ['question', 'candidate_pages', 'policy_chunks']}
    for page in row['candidate_pages']:
        assert sha(page['path']) == page['sha256']

    def execute(mode):
        if mode == 'scope':
            return pair.scope(online)
        if mode in ['compiled', 'eager']:
            return pair.execute_policy(online, compiled=mode == 'compiled')
        if mode == 'fusion':
            return pair.fusion(online)
        if mode in ['dr_visual', 'dr_visual_text']:
            return pair.planned_visual(online, textual=mode == 'dr_visual_text')
        tick = time.perf_counter()
        stage = pair.call(0 if mode == 'visual_rag' else 1, mode,
            DIRECT if mode == 'visual_rag' else BASE,
            'Question: ' + row['question'] + ('' if mode == 'visual_rag' else '\n\nRetrieved supporting text chunks:\n' + context(row['policy_chunks'])),
            row['candidate_pages'] if mode == 'visual_rag' else None, 256)
        return dict(answer=stage['answer'], trace=[stage], wall_seconds=time.perf_counter()-tick,
                    gpu_seconds=stage['generation_gpu_seconds'])

    def clean(result):
        for stage in result['trace']:
            stage.pop('hidden', None)
        return result

    # This input has never been used for fitting; warmup only initializes the
    # exact inference shapes. QA weights/adapters remain frozen throughout.
    warm = {}
    try:
        for mode in ['scope', 'fusion', 'dr_visual', 'dr_visual_text']:
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 180:
                raise TimeoutError('Allocation guard before warmup stage.')
            warm[mode] = clean(execute(mode))
        previous['warmup'] = {k:dict(wall_seconds=v['wall_seconds'], gpu_seconds=v['gpu_seconds'],
            answer_sha256=hashlib.sha256(v['answer'].encode()).hexdigest()) for k,v in warm.items()}
        order = list(MODES)
        random.Random('328-fresh-counterbalance::' + family + '::' + row['id']).shuffle(order)
        previous['order'] = order
        for mode in order:
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 180:
                raise TimeoutError('Checkpoint incomplete paired window; repeat whole window on resumption.')
            previous['modes'][mode] = clean(execute(mode))
            atomic(path, previous)
        modes = previous['modes']
        checks = {mode+'_warmup_answer_parity':modes[mode]['answer']==warm[mode]['answer'] for mode in warm}
        checks['same_eager_compiled_answer'] = modes['eager']['answer'] == modes['compiled']['answer']
        checks['same_eager_compiled_action'] = modes['eager']['action'] == modes['compiled']['action']
        checks['same_empty_fallback_guard'] = modes['eager']['empty_fallback_guard'] == modes['compiled']['empty_fallback_guard']
        core = {'joint','text','search','locate','ground','solve'}
        scope_trace = {v['stage']:v['answer'] for v in warm['scope']['trace'] if v['stage'] in core}
        for name in ['scope','compiled','eager']:
            actual = modes[name]
            if name == 'scope' or actual['scope_executed']:
                checks[name+'_scope_stage_parity'] = {v['stage']:v['answer'] for v in actual['trace'] if v['stage'] in core} == scope_trace
        for name in ['compiled','eager']:
            actual = modes[name]
            if actual['action'] == 0 or actual['empty_fallback_guard']:
                checks[name+'_returns_scope'] = actual['answer'] == modes['scope']['answer']
            elif actual['action'] == 2:
                checks[name+'_returns_exact_fusion'] = actual['answer'] == modes['fusion']['answer']
            else:
                visual = next(v['answer'] for v in modes['fusion']['trace'] if v['stage']=='fusion_visual')
                checks[name+'_returns_exact_visual_reader'] = actual['answer'] == extract_sections(visual)['Answer'].strip()
        previous.update(checks=checks, complete=all(checks.values()),
            answers={k:v['answer'] for k,v in modes.items()},
            policy_frozen=True, no_reference_seen_by_student=True,
            same_host_and_allocation_for_all_measured_modes=True,
            actual_parallel_modes_not_cost_replay=True, no_online_teacher=True,
            source_group_id=row['source_group_id'])
        atomic(path, previous)
        assert all(checks.values()), checks
        print(json.dumps(dict(family=family,id=row['id'],complete=True,action=modes['compiled']['action'])),flush=True)
    except TimeoutError as error:
        previous.update(complete=False, resumption_reason=str(error))
        atomic(path, previous)
        print(json.dumps(dict(family=family,id=row['id'],checkpoint_only=True)),flush=True)
    finally:
        pair.pool.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare','collect'])
    parser.add_argument('--task',type=int)
    parser.add_argument('--worker',type=int)
    parser.add_argument('--model')
    args = parser.parse_args()
    prepare() if args.phase=='prepare' else collect(args)
