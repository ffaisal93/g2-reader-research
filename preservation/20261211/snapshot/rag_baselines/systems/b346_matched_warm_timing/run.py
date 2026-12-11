import argparse
import fcntl
import os
import random
import socket
import time

from systems.b346_matched_warm_timing.common import *


def execution(row, method, phase, family, baseline, learned):
    salt = '346:' + phase + ':' + family + ':' + row['id'] + ':' + method
    baseline.cache_salt = salt
    learned.cache_salt = salt
    if method == 'check_refine':
        result = learned.scope(row)
    elif method == 'adaptive_refine':
        result = learned.execute_policy(row)
    else:
        result = baseline.execute(row, method)
    for stage in result['trace']:
        stage.pop('hidden', None)
    result['cache_salt'] = salt
    return result


def main(args):
    from systems.b334_bge7.run import Baselines
    from systems.b334_bge7.retrieval import Corpus
    from systems.b339_complete_model_suite.critic import make_pair
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    assert sha(HERE / 'INPUTS.jsonl') == manifest['input_sha256']
    rows = [r for r in assigned(args.family, args.batch, args.worker)
            if not (HERE / 'full' / args.family / stem(r)).exists()]
    if not rows:
        return
    baseline = Baselines(args.endpoint, {})
    learned = make_pair(args.family, args.endpoint)
    learned.baselines = baseline
    corpora = {}

    def bind(row):
        if row['dataset'] not in corpora:
            corpora[row['dataset']] = Corpus(row['dataset'])
        baseline.indexes[row['dataset']] = corpora[row['dataset']].for_pool(row['allowed_documents'])
        baseline.previous.indexes = baseline.indexes

    def execute(row, method, phase):
        return execution(row, method, phase, args.family, baseline, learned)

    job = os.environ.get('SLURM_JOB_ID', 'local')
    warm_path = HERE / 'warm' / args.family / (job + '_' + str(args.worker) + '.json')
    try:
        bind(rows[0])
        warm = {method: execute(rows[0], method, 'warm') for method in METHODS}
        atomic(warm_path, dict(question=rows[0]['id'], methods=warm, excluded_from_measurement=True))
        for row in rows:
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 240:
                break
            with (HERE / 'locks' / args.family / (stem(row) + '.lock')).open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                dest = HERE / 'full' / args.family / stem(row)
                if dest.exists():
                    continue
                bind(row)
                partial = HERE / 'partial' / args.family / stem(row)
                modes = json.loads(partial.read_text()) if partial.exists() else {}
                order = list(METHODS)
                random.Random('346:' + args.family + ':' + row['id']).shuffle(order)
                for method in order:
                    if method in modes:
                        continue
                    value = execute(row, method, 'measured')
                    value.update(warmup_record=str(warm_path), warmup_sha256=sha(warm_path),
                        job=job, host=socket.gethostname(), worker=args.worker,
                        allocated_gpus_per_worker=2*MODELS[args.family]['tp'])
                    modes[method] = value
                    atomic(partial, modes)
                atomic(dest, dict(id=row['id'], dataset=row['dataset'], family=args.family,
                    modes=modes, complete=True, no_online_reference_or_teacher=True,
                    source_config_sha256=sha(config_path(args.family)), route_policy_sha256=sha(policy_path(args.family))))
    finally:
        baseline.pool.shutdown(wait=True)
        learned.pool.shutdown(wait=True)
        learned.cache_pool.shutdown(wait=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--batch', required=True, type=int)
    p.add_argument('--worker', required=True, type=int)
    p.add_argument('--endpoint', required=True)
    main(p.parse_args())
