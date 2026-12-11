"""Final one-run coverage, frozen-model and no-online-reference audit."""
import json
import math
import time
from systems.b339_complete_model_suite.common import *


def main():
    from systems.b339_complete_model_suite.teacher import primary_key
    dependency = json.loads((DEPENDENCY/'FINAL_AUDIT.json').read_text())
    assert dependency['complete'] and dependency['questions'] == 2271 and dependency['repetitions'] == 1
    manifest = json.loads((HERE/'MANIFEST.json').read_text())
    assert manifest['measured_runs'] == 1 and manifest['completed_cells'] == 23
    rows = read(HERE/'INPUTS.jsonl')
    assert len(rows) == len({r['id'] for r in rows}) == 2271
    assert sha(HERE/'INPUTS.jsonl') == manifest['benchmark_input_sha256']
    for family, methods in manifest['completed'].items():
        for method, original in methods.items():
            assert sha(ROOT/'experiments'/original['experiment']/'RESULTS.json') == original['result_sha256']
    for family in NEW:
        frozen = json.loads((HERE/'frozen'/(family+'_FROZEN.json')).read_text())
        assert frozen['complete'] and frozen['no_benchmark_inputs_or_outcomes_fitted']
        assert frozen['config_sha256'] == sha(config_path(family))
        assert frozen['policy_sha256'] == sha(policy_path(family))
        config = json.loads(config_path(family).read_text())
        assert config['family'] == family
        for name, checksum, tail in [('adapter', 'adapter_sha256', 'adapter_model.safetensors'),
            ('absolute_head', 'absolute_sha256', None), ('ranking_head', 'ranking_sha256', None)]:
            path = Path(config[name])
            assert sha(path/tail if tail else path) == config[checksum]
    for family in MODELS:
        methods = missing_methods(family)
        for row in rows:
            record = json.loads((HERE/'full'/family/stem(row)).read_text())
            assert record['complete'] and record['no_online_reference_or_teacher']
            assert record['family'] == family and record['id'] == row['id']
            assert set(record['modes']) == set(methods)
            for method, value in record['modes'].items():
                if family == 'q3vl_32b' and method in FIXED:
                    fixed = json.loads((HERE/'fixed'/family/stem(row)).read_text())
                    assert value == fixed['modes'][method]
                assert isinstance(value['answer'], str)
                assert math.isfinite(value['wall_seconds']) and value['wall_seconds'] >= 0
                label = json.loads((HERE/'teacher/primary'/(primary_key(row, value['answer'])+'.json')).read_text())
                assert label.get('finish_reason', 'stop') == 'stop'
                assert all(type(label['judge'].get(k)) is bool for k in KEYS)
                if not value['answer'].strip():
                    assert not any(label['judge'][k] for k in KEYS)
    from systems.b339_complete_model_suite.report import main as report
    assert report(dict(phase='complete')) == 35
    atomic(HERE/'FINAL_AUDIT.json', dict(complete=True, models=5, methods=7,
        questions_per_cell=2271, measured_runs=1, preserved_cells=23, newly_evaluated_cells=12,
        no_online_reference_or_teacher=True, new_models_have_own_checkers_and_policies=True,
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in (ROOT/'systems/b339_complete_model_suite').glob('*.py')},
        unix=time.time()))


if __name__ == '__main__':
    main()
