"""Historical vLLM baselines and full SCOPE-C, with explicit provenance."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/b330_scope_deployment'


def main():
    history = list(csv.DictReader((ROOT / 'papers/draft_refine_acl_20261030/data/results.csv').open()))
    original = {r['id']: r for r in map(json.loads, (ROOT / 'experiments/b131_multifamily_base/data/questions.jsonl').open())}
    inputs = [json.loads(line) for line in (HERE / 'FULL_INPUTS.jsonl').open()]
    assert len(inputs) == len(original) == 2271
    assert {r['id'] for r in inputs} == set(original)
    for row in inputs:
        old = original[row['id']]
        assert row['question'] == old['question']
        assert row['candidate_pages'] == old['candidate_pages']
        assert row['policy_chunks'] == old['visdom_chunks']
    full_path = HERE / 'full/RESULTS.json'
    full = json.loads(full_path.read_text()) if full_path.exists() else {}
    lines = ['# Full-benchmark vLLM comparison', '',
        '2,271 identical questions per model. Historical baseline quality is reused; full SCOPE-C generation and anonymous grading are in progress. No pilot score is substituted for a full-benchmark score.', '',
        'All input questions, visual page lists, and original-question text retrieval lists were checked against the historical multifamily input file and match exactly. Method-specific evidence requests and prompts differ by design. The new run uses vLLM generation and the unchanged native-HF SCOPE-C critic.', '',
        '| Model | Method | Strict | Factual | Complete | Avg3 | Provenance |',
        '|---|---|---:|---:|---:|---:|---|']
    for family, model in [('q3', 'Qwen3-VL-2B'), ('q35', 'Qwen3.5-2B'), ('gemma4_e4b', 'Gemma-4-E4B')]:
        for system, label in [('VisDoM — base reader', 'VisDoM'), ('B116 visual-only', 'DR-V'), ('B116 + text', 'DR-VT')]:
            matches = [r for r in history if r['model'] == model and r['system'] == system]
            assert len(matches) == 1, (model, system)
            r = matches[0]
            lines.append('| ' + model + ' | ' + label + ' | ' + ' | '.join(r[k] for k in ['strict', 'factual', 'complete', 'average']) + ' | Historical vLLM |')
        measured = full.get('models', {}).get(family, {})
        for mode, label in [('compiled', 'SCOPE-C'), ('fusion', 'VisDoM control (current formatting)')]:
            row = measured.get('split', {}).get(mode, {})
            if full.get('all_quality_graded') and measured.get('n') == 2271:
                numbers = [f'{x:.2f}' for x in row['percentages'] + [row['avg3']]]
            else:
                numbers = ['pending'] * 4
            lines.append('| ' + model + ' | ' + label + ' | ' + ' | '.join(numbers) + ' | New full run |')
    lines += ['',
        'Historical VisDoM and the new control share released reader/fusion budgets (512/512/1,000) and the generic answer instruction. Source serialization differs: the new control adds page/chunk identifiers and includes an explicit system message. They are reported as separate rows. Runtime/library versions also differ; using vLLM does not imply bit-identical generations.', '',
        'SCOPE-C uses its frozen adaptive computation and trained source critic; DR-V and DR-VT retain their published fixed pipelines. This compares complete methods, not an isolated controller effect. Historical quality alone supplies no matched serving latency or GPU-cost measurement.', '',
        'Historical score source: `papers/draft_refine_acl_20261030/data/results.csv`. New full records, grading and timing: `experiments/b330_scope_deployment/full/`. Original native-HF and pilot results remain unchanged.', '']
    (HERE / 'COMPARABLE_RESULTS.md').write_text('\n'.join(lines))
    (HERE / 'COMPARABILITY_AUDIT.json').write_text(json.dumps(dict(
        cases=2271, question_ids_match=True, questions_match=True,
        visual_page_lists_match=True, original_question_text_chunks_match=True,
        baseline_scores_reused=True, same_generation_engine_family='vLLM',
        identical_runtime_versions_not_claimed=True,
        visdom_source_serialization_differs=True,
        exact_control='New full VisDoM control uses current SCOPE-C fallback formatting.',
        no_pilot_scores_in_full_table=True), indent=2) + '\n')


if __name__ == '__main__':
    main()
