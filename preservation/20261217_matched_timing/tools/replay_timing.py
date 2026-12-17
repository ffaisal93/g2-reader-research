"""Audit restored timing records without GPUs, network access or original absolute paths."""
import argparse
import functools
import hashlib
import json
import math
import statistics
from pathlib import Path


@functools.lru_cache(maxsize=None)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path, help='Restored rag_baselines directory')
    args = parser.parse_args()
    root = args.project.resolve()
    exp = root / 'experiments/b361_matched_all_method_timing'
    paper = root / 'papers/draft_refine_acl_20261030'
    result = json.loads((exp / 'RESULTS.json').read_text())
    manifest = json.loads((exp / 'MANIFEST.json').read_text())
    assert result['complete']
    assert digest(exp / 'INPUTS.jsonl') == manifest['input_sha256']
    expected = {json.loads(line)['id'] for line in (exp / 'INPUTS.jsonl').read_text().splitlines()}
    assert len(expected) == 64
    methods = set(result['methods'])
    assert len(methods) == 9
    total = 0
    for family, cells in result['models'].items():
        records = [json.loads(p.read_text()) for p in (exp / 'full' / family).glob('*.json')]
        assert len(records) == 64 and {r['id'] for r in records} == expected
        for row in records:
            assert row['complete'] and set(row['modes']) == methods
            assert row['no_online_reference_or_teacher']
            assert len({(v['job'], v['host'], v['worker'], v['warmup_sha256'])
                        for v in row['modes'].values()}) == 1
            for method, value in row['modes'].items():
                seconds = value['wall_seconds']
                assert math.isfinite(seconds) and seconds >= 0
                # Always use the restored copy, even if the original path still exists.
                suffix = value['warmup_record'].split('/rag_baselines/', 1)[1]
                assert not Path(suffix).is_absolute() and '..' not in Path(suffix).parts
                warm_path = root / suffix
                assert digest(warm_path) == value['warmup_sha256']
                warm = json.loads(warm_path.read_text())
                assert warm['excluded_from_measurement'] and set(warm['methods']) == methods
                assert ':measured:' in value['cache_salt']
                assert ':warm:' in warm['methods'][method]['cache_salt']
                assert value['cache_salt'] != warm['methods'][method]['cache_salt']
                assert value['clock_boundary'] == 'warm_answering_after_initial_evidence_retrieval'
                if method == 'g2_reader':
                    assert value['initial_retrieval_outside_timer'] and value['nested_retrieval_inside_timer']
                    assert value['source_pool_filter'] and value['neighbor_filter']
        for method, cell in cells.items():
            assert cell['n'] == 64
            mean = statistics.mean(r['modes'][method]['wall_seconds'] for r in records)
            assert math.isclose(mean, cell['mean_seconds'], rel_tol=1e-12, abs_tol=1e-12)
            total += 1
    assert total == 45
    ledger = json.loads((paper / 'data/main_comparison_verified.json').read_text())
    before = json.loads((exp / 'QUALITY_BEFORE_TIMING.json').read_text())
    assert all(value == ledger['models'][f][m][k]
               for f, mm in before.items() for m, c in mm.items() for k, value in c.items())
    assert ledger['matched_timing']['results_sha256'] == digest(exp / 'RESULTS.json')
    assert ledger['matched_timing']['audit_sha256'] == digest(exp / 'FINAL_AUDIT.json')
    print(json.dumps(dict(complete=True, model_method_cells=total, questions_per_model=64,
                          question_records=320, measured_executions=2880,
                          original_quality_unchanged=True, warmup_hashes_valid=True,
                          all_means_replayed=True, publication_hashes_match=True), indent=2))


if __name__ == '__main__':
    main()
