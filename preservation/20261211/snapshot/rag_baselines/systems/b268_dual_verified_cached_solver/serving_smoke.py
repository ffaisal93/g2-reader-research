"""FIT-only equivalence check for conditional execution, not a quality study."""
import argparse, hashlib, json
from pathlib import Path
from peft import PeftModel
from systems.b268_dual_verified_cached_solver.data import HERE
from systems.b268_dual_verified_cached_solver.serving import solve
from systems.b267_cached_adaptive_solver.core import potential_edit
from systems.b262_cached_visual_selector.smoke import capture
from systems.b156_native_source_clean_policy.native import read, atomic

def main():
    from systems.b138_state_aware_cascade.runner import Reader, MODELS
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--model-root', required=True)
    args = p.parse_args()
    family, index = ['q3', 'q35'][args.index // 4], args.index % 4
    rows = [r for r in read(HERE / 'data' / (family + '.jsonl')) if r['split'] == 'fit' and not r['intervention']]
    row = sorted(rows, key=lambda r: hashlib.sha256(('conditional-serving268' + r['id']).encode()).hexdigest())[index]
    dest = HERE / 'serving_smoke' / family / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json')
    if dest.exists():
        return
    reader = Reader(family, str(Path(args.model_root) / MODELS[family]))
    model = PeftModel.from_pretrained(reader.model, str(HERE / 'training' / family / 'adapter'), is_trainable=False)
    model.eval()
    with model.disable_adapter():
        value, state = capture(reader, VISUAL_PRIORITY, 'Question: ' + row['question'] + '\n\nRetrieved supporting text chunks:\n' + context(row['policy_chunks']), row['candidate_pages'])
    assert value['answer'] == row['draft']
    forced = potential_edit(reader, state, row['question'], row['ground'], cap=512)
    edited = solve(reader, state, row['question'], row['ground'], row['draft'], threshold=-1., cap=512)
    kept = solve(reader, state, row['question'], row['ground'], row['draft'], threshold=1., cap=512)
    assert forced['edit_answer'] == edited['raw_edit_answer'], 'Conditional B differs from calibration B'
    assert forced['probability_B'] == edited['probability_B'] == kept['probability_B']
    assert kept['answer'] == row['draft'] and kept['action'] == 'A' and kept['decision_and_answer_tokens'] == 1
    atomic(dest, dict(id=row['id'], family=family, fit_only=True, quality_claim=False, full_pipeline_cost_claim=False, conditional_edit_matches_counterfactual_raw=True, probability_exact=True, keep_returns_draft_without_edit_tokens=True, edit=edited, keep=kept))
    print(json.dumps(dict(family=family, id=row['id'], technical_check_passed=True)), flush=True)

if __name__ == '__main__':
    main()
