from systems.b346_matched_warm_timing.common import *


def main():
    if (HERE / 'MANIFEST.json').exists():
        return
    for name in ['logs', 'frontier', 'tasks', 'warm', 'partial', 'full', 'locks']:
        (HERE / name).mkdir(parents=True, exist_ok=True)
    source = ROOT / 'experiments/b344_check_refine_candidate_pilot/INPUTS.jsonl'
    rows = read(source)
    assert len(rows) == 64
    (HERE / 'INPUTS.jsonl').write_bytes(source.read_bytes())
    for family in MODELS:
        for name in ['warm', 'partial', 'full', 'locks']:
            (HERE / name / family).mkdir(exist_ok=True)
    atomic(HERE / 'MANIFEST.json', dict(models=MODELS, methods=METHODS,
        questions=64, input_sha256=sha(source), outcome_blind_cohort=True,
        cohort='Same previously fixed, balanced 64-question panel for all methods and models. This is not the 2,271-question population mean.',
        warmup='Every answering method on first assigned question, discarded and separately recorded. Independent warm/measurement cache salts. Warm again after an allocation restart.',
        measurements='One fresh measurement per method/question; no generated-answer reuse across methods. Existing frozen main-suite models, checker weights and policies.',
        timing='Complete method wall time after explicit warmup, including image preparation, source checking and DR-VT Search retrieval. Excludes model loading, initial precomputed BGE retrieval, offline indexing, training and judging.',
        allocation='Generator and native checker use separate devices, TP1+TP1 or TP2+TP2 for32B. Checker devices remain allocated but idle for fixed baselines.',
        dependencies=['b339_complete_model_suite', 'b345_candidate_checker_retraining'],
        no_references_or_judge=True, no_training=True, no_benchmark_policy_selection=True))
    atomic(HERE / 'STATE.json', dict(phase='waiting_for_score_experiments', submissions=[]))


if __name__ == '__main__':
    main()
