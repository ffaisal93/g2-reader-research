"""User-authorized full comparison; preserve the original pilot gate outcome."""
import fcntl
import json
import time

from systems.b330_scope_deployment.audit import HERE, ROOT, FAMILIES, read, atomic, sha
import systems.b330_scope_deployment.workflow as workflow
from systems.b330_scope_deployment.workflow_repaired import submit


def prepare():
    results = json.loads((HERE / 'balanced/RESULTS.json').read_text())
    assert results['all_quality_graded']
    deltas = {}
    for family in FAMILIES:
        methods = results['families'][family]['methods']
        deltas[family] = methods['split_compiled']['quality']['avg3'] - methods['split_fusion']['quality']['avg3']
        assert deltas[family] > 0, (family, deltas[family])
    # The old gate remains failed in the archived results. This is a disclosed
    # user-directed change of expansion objective, not a retrospective pass.
    amendment = dict(
        authorization='User: Qwen3.5 native regression is acceptable as long as SCOPE-C outperforms VisDoM; continue to obtain comparable SCOPE-C results.',
        criterion='Pilot split SCOPE-C Avg3 exceeds split VisDoM fusion Avg3 for every model.',
        original_gate_passed=results['full_expansion_gate_passed'],
        original_results_sha256=sha(HERE / 'balanced/RESULTS.json'),
        pilot_scope_c_minus_matched_visdom_avg3_pp=deltas,
        no_weights_policy_threshold_prompt_or_budget_changes=True,
        full_benchmark_is_validation_not_guaranteed_improvement=True,
        historical_baselines='Retain original vLLM quality rows with protocol differences disclosed; acquire matched full vLLM fusion control.',
    )
    # Inspect the actual measured rows rather than editing any gate result.
    assert all((HERE / 'balanced/teacher' / ('COMPLETE_' + str(i) + '.json')).exists() for i in range(4))
    for family in FAMILIES:
        assert json.loads((HERE / 'alignment' / ('worker' + str({'q3': 0, 'q35': 1, 'gemma4_e4b': 3}[family]) + '.json')).read_text())['accepted']
    frozen = json.loads((HERE / 'FROZEN_SERVING.json').read_text())
    for name, checksum in frozen['code_sha256'].items():
        assert sha(ROOT / name) == checksum, name
    atomic(HERE / 'EXPANSION_AMENDMENT.json', amendment)
    rows = read(ROOT / 'experiments/b322_scope_fullbenchmark/INPUTS.jsonl')
    rows = [{k: row[k] for k in ['id', 'dataset', 'question', 'candidate_pages', 'policy_chunks']} for row in rows]
    assert len(rows) == 2271 and len({row['id'] for row in rows}) == 2271
    inputs = HERE / 'FULL_INPUTS.jsonl'
    if inputs.exists():
        assert read(inputs) == rows
    else:
        inputs.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    protocol = dict(n_per_model=2271, families=FAMILIES, input_sha256=sha(inputs),
        serving_sha256=sha(HERE / 'FROZEN_SERVING.json'), n_shards=192,
        questions_per_worker='11 or12', modes=['compiled', 'fusion'],
        native_full_quality_reference='Original frozen B328 outputs, separately labelled; no spliced latency.',
        warmup='Both methods on first assigned input, then distinct cache salt for measurement; warmup output excluded.',
        offline_grading_only=True, no_training_or_threshold_or_prompt_updates=True,
        expansion_amendment_sha256=sha(HERE / 'EXPANSION_AMENDMENT.json'))
    path = HERE / 'full/PROTOCOL.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        atomic(path, protocol)


def main():
    workflow.submit = submit
    with (HERE / 'COMPARABLE_COORDINATOR.lock').open('a') as coordinator:
        fcntl.flock(coordinator, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        while True:
            with (HERE / 'WORKFLOW.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = json.loads((HERE / 'STATE.json').read_text())
                state['expansion_authorization'] = 'EXPANSION_AMENDMENT.json'
                active = {row[0] for row in workflow.queue()}
                finished = workflow.advance_full(state, active)
                from systems.b330_scope_deployment.comparable_report import main as comparison_report
                comparison_report()
                workflow.promote_pending(state)
                state['unix'] = time.time()
                atomic(HERE / 'STATE.json', state)
                print(json.dumps({k: state[k] for k in ['phase', 'full_complete_questions', 'full_complete_tasks'] if k in state}), flush=True)
            if finished:
                return
            time.sleep(20)


if __name__ == '__main__':
    main()
