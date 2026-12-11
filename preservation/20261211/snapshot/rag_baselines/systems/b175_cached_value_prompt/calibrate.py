"""Fixed learned weights; development threshold and conservative cost screen."""
import hashlib, json
import numpy as np
from sklearn.metrics import roc_auc_score
from systems.b175_cached_value_prompt.train import HERE, CHEAP, ROOT, KEYS
from systems.b156_native_source_clean_policy.native import atomic


def main(families=None):
    cheapmap = json.loads((CHEAP / 'teacher/MAP.json').read_text())
    full = ROOT / 'experiments/b158_native_continuation_value'
    fullmap = json.loads((full / 'teacher/MAP.json').read_text())
    results = {}
    families = families or ['q3', 'q35', 'gemma4_e4b']
    for family in families:
        paths = sorted((HERE / 'training' / family / 'scores').glob('*.json'))
        assert len(paths) == 128, (family, len(paths))
        cp = HERE / 'training' / family / 'policy.pt'
        digest = hashlib.sha256(cp.read_bytes()).hexdigest()
        rows = [json.loads(p.read_text()) for p in paths]
        before, after, costs = {}, {}, {}
        for r, p in zip(rows, paths):
            qid = r['id']; assert r['checkpoint_sha256'] == digest
            b = json.loads((CHEAP / 'teacher/primary' / (cheapmap['calibration::' + family + '::' + qid] + '.json')).read_text())['judge']
            a = json.loads((full / 'teacher/primary' / (fullmap[family + '::' + qid] + '.json')).read_text())['judge']
            before[qid] = np.array([int(b[k]) for k in KEYS]); after[qid] = np.array([int(a[k]) for k in KEYS])
            costs[qid] = json.loads((full / 'reference' / family / p.name).read_text())['reference']['gpu_seconds']
        arms = {}
        for field in ['probability_continue', 'zero_prompt_probability_continue']:
            eligible = [r for r in rows if r['eligible']]
            # Accept only scores below every observed harmful continuation miss.
            boundary = min([r[field] for r in eligible if (after[r['id']] > before[r['id']]).any()], default=1.)
            accepted = [r['id'] for r in eligible if r[field] < boundary]
            upper = max([r[field] for r in eligible if r['id'] in accepted], default=-1.)
            threshold = (upper + boundary) / 2
            delta = sum((before[q] - after[q] for q in accepted), np.zeros(3, dtype=int))
            prefix_cost = sum(r['generation']['generation_gpu_seconds'] + r['policy_gpu_seconds'] for r in rows)
            net = 100 * (sum(costs[q] for q in accepted) - prefix_cost) / sum(costs.values())
            labels = [int((after[r['id']] > before[r['id']]).any()) for r in eligible]
            arms[field] = dict(accepted=len(accepted), accepted_ids=accepted, threshold=threshold,
                risk_AUC=float(roc_auc_score(labels, [r[field] for r in eligible])),
                quality_delta_counts=delta.tolist(), net_gpu_forecast_percent=net,
                actual_cascade_execution_required=True)
            if field == 'probability_continue':
                atomic(HERE / 'calibrated' / family / 'selected.json', dict(family=family,
                    policy_path=str(cp), policy_sha256=digest, threshold=threshold,
                    profile='full' if family=='q35' else 'fusion', confirmation_used=False,
                    calibration_weight_updates=False))
                for r, p in zip(rows, paths):
                    atomic(HERE / 'calibration' / family / p.name, dict(id=r['id'], accepted=r['id'] in accepted,
                        probability_continue=r[field], eligible=r['eligible']))
        results[family] = arms
    atomic(HERE / ('DEVELOPMENT_SCREEN.json' if len(families)==3 else 'PARTIAL_SCREEN_'+'_'.join(families)+'.json'), dict(models=results, success_demonstrated=False,
        all_model_screen_promising=len(families)==3 and all(v['probability_continue']['net_gpu_forecast_percent'] >= 5 and
            v['probability_continue']['accepted'] > 0 for v in results.values()),
        confirmation_used=False, teacher_online=False, new_teacher_calls=0,
        scope='Threshold calibration and additive cost forecast only. Actual warmed paired serving, cheap controls, and independent confirmation still required.'))
    print(json.dumps(results), flush=True)


if __name__ == '__main__': main()
