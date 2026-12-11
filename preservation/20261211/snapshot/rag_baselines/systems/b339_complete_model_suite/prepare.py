"""Audit completed cells and freeze the requested follow-on workload."""
import collections
import json
import time
from systems.b339_complete_model_suite.common import *


def main():
    for name in ['logs', 'frontier', 'runtime', 'teacher/primary', 'frozen', 'tasks', 'training', 'features', 'dev', 'partial', 'full', 'smoke', 'qa_locks']:
        (HERE / name).mkdir(parents=True, exist_ok=True)
    bench = ROOT / 'experiments/b334_bge7/INPUTS.jsonl'
    rows = read(bench)
    assert len(rows) == len({r['id'] for r in rows}) == 2271
    dev = read(ROOT / 'experiments/b324_clean_global_options/INPUTS.jsonl')
    assert collections.Counter(r['split'] for r in dev) == {'fit': 234, 'cal': 134}
    assert not {r['id'] for r in rows} & {r['id'] for r in dev}
    groups = {s: {r['source_group_id'] for r in dev if r['split'] == s} for s in ['fit', 'cal']}
    assert not groups['fit'] & groups['cal']
    # Existing public-development source audit includes benchmark source exclusion.
    public_audit = ROOT / 'experiments/b322_scope_fullbenchmark/next_sourceview_preparation/PREPARATION.json'
    source_audit = json.loads(public_audit.read_text())
    assert not source_audit['fit_CAL_source_overlap'] and not source_audit['benchmark_source_overlap']
    for name, values in [('INPUTS.jsonl', rows), ('DEVELOPMENT_RAW.jsonl', dev)]:
        dest = HERE / name
        body = bench.read_text() if name == 'INPUTS.jsonl' else ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in values)
        if dest.exists():
            assert read(dest) == values
        if not dest.exists() or dest.read_text() != body:
            dest.write_text(body)
    smoke = [next(r for r in rows if r['dataset'] == d) for d in sorted({r['dataset'] for r in rows})]
    (HERE / 'SMOKE_INPUTS.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in smoke))
    gold = read(ROOT / 'experiments/b324_clean_global_options/DIAGNOSTIC.jsonl')
    assert len(gold) == 368
    (HERE / 'DEVELOPMENT_GOLD.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in gold))
    old = {e: json.loads((ROOT / 'experiments' / e / 'RESULTS.json').read_text())
           for e in ['b331_matched_baselines', 'b334_bge7', 'b336_qwen35_4b_baselines']}
    completed, missing = {}, {}
    for family in MODELS:
        completed[family] = {}
        for method in METHODS:
            source = None
            source_method = method
            if family in ['q3', 'q35', 'gemma4_e4b']:
                if method in ['visual_rag', 'dr_v']:
                    source = 'b331_matched_baselines'
                elif method in ['text_rag', 'visdom', 'dr_vt', 'adaptive_refine']:
                    source = 'b334_bge7'
                    if method == 'adaptive_refine':
                        source_method = 'compiled'
            elif family == 'q35_4b' and method in FIXED:
                source = 'b336_qwen35_4b_baselines'
            if source:
                value = old[source]['models'][family][source_method]
                assert old[source]['all_quality_graded'] and value['n'] == 2271
                assert len(value['percentages']) == 3 and 'avg3' in value
                completed[family][method] = dict(experiment=source, method=source_method, result=value,
                    result_sha256=sha(ROOT / 'experiments' / source / 'RESULTS.json'))
        missing[family] = [m for m in METHODS if m not in completed[family]]
        assert model_path(family).is_dir(), model_path(family)
        for name in ['full', 'partial', 'smoke', 'qa_locks', 'dev', 'features', 'training']:
            (HERE / name / family).mkdir(parents=True, exist_ok=True)
    manifest = dict(models=MODELS, methods=METHODS, completed=completed, missing=missing,
        completed_cells=sum(map(len, completed.values())), missing_cells=sum(map(len, missing.values())),
        questions_per_cell=2271, measured_runs=1, text='Question-specific BGE-base-en-v1.5 top7',
        images='Same original five retrieved page images', judge='Same anonymous local Qwen3.5-27B reference-conditioned three-label rubric',
        wait_for=str(DEPENDENCY / 'FINAL_AUDIT.json'), no_new_gpu_jobs_before_dependency_complete=True,
        benchmark_input_sha256=sha(bench), development_source_audit_sha256=sha(public_audit),
        development=dict(fit=234, calibration=134, source_disjoint=True, separate_model_specific_checkers=True,
            adapter='Frozen generator; verification-only language LoRA r8 alpha16, four epochs, seed292; lr5e-5 and quality-head lr1e-3',
            quality_readout='Three source-supervised logistic readouts, C1, scalar RMS normalization folded into a linear layer',
            rank_readout='Within-question quality differences, equal context weights, Ridge alpha1, no intercept',
            route_policy='Same five actions, 41 observable features, nine split positions, min16 per leaf, depth0..3 chosen on five FIT source-group folds; time penalties and promotion selected on CAL only'),
        global_gpu_job_cap=25, gpus_per_job=8, no_benchmark_fitting=True, created_unix=time.time())
    assert manifest['completed_cells'] == 23 and manifest['missing_cells'] == 12
    atomic(HERE / 'MANIFEST.json', manifest)
    if not (HERE / 'STATE.json').exists():
        atomic(HERE / 'STATE.json', dict(phase='waiting_for_author_code_run', submissions=[], unix=time.time()))
    print(json.dumps(dict(completed=manifest['completed_cells'], missing=missing), indent=2))


if __name__ == '__main__':
    main()
