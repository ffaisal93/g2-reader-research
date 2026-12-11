"""Check saved weights, fit/CAL separation and every delivered graded answer."""
from systems.b345_candidate_checker_retraining.common import *
import math


def main():
    from systems.b138_state_aware_cascade.canonical import key as answer_key
    rows = read(HERE / 'INPUTS.jsonl')
    for marker in ['SOURCE_REUSE_AUDIT.json', 'CACHED_DEVELOPMENT_JUDGE_AUDIT.json']:
        assert json.loads((HERE / marker).read_text())['complete']
    summary = {}
    for key in MODELS:
        config = json.loads(config_path(key).read_text())
        marker = json.loads((HERE / 'frozen' / (key + '_FROZEN.json')).read_text())
        assert marker['config_sha256'] == sha(config_path(key)) and config['no_benchmark_fitting']
        for field, checksum, tail in [('adapter', 'adapter_sha256', 'adapter_model.safetensors'), ('absolute_head', 'absolute_sha256', None), ('ranking_head', 'ranking_sha256', None)]:
            path = Path(config[field])
            assert sha(path / tail if tail else path) == config[checksum]
        training = read(HERE / 'data' / (key + '.jsonl'))
        assert training and all(r['split'] == 'fit' for r in training)
        assert not {r['id'] for r in training} & {r['id'] for r in rows}
        records = []
        for row in rows:
            record = json.loads((HERE / 'variant_runs' / variant(key) / 'full' / base_family(key) / stem(row)).read_text())
            assert record['complete'] and record['reference_blind'] and record['checker_retrained']
            assert record['source_config_sha256'] == sha(config_path(key))
            assert record['common_full_visual_text_checker'] == (spec(key)['view'] == 'vt')
            assert all(math.isfinite(s['ranking_score']) and all(0 <= p <= 1 for p in s['quality_probabilities']) for s in record['scores'].values())
            body = record['modes'][variant(key)]['answer']
            grade = json.loads((HERE / 'teacher/primary' / (answer_key(row['id'], body) + '.json')).read_text())
            assert all(type(grade['judge'][k]) is bool for k in KEYS)
            records.append(record)
        summary[key] = dict(answers=len(records), supervised_fit_questions=len(training), view=config['view'], feature=config['feature'], threshold=config['threshold'])
    sources = list((ROOT / 'systems/b345_candidate_checker_retraining').glob('*.py'))
    sources += [ROOT / 'systems/b344_check_refine_candidate_pilot' / name for name in ['run.py', 'common.py']]
    sources += [ROOT / 'systems/b339_complete_model_suite/critic.py']
    atomic(HERE / 'FINAL_AUDIT.json', dict(complete=True, questions_per_model=64, separately_trained_checkers=12, source_supervised_training=True, no_benchmark_fitting=True, models=summary, code_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources}, unix=time.time()))


if __name__ == '__main__':
    main()
