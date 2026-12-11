import argparse
import fcntl
import os
import time
import hashlib
import gc
from systems.b347_visual_text_confirmation.common import *


def generate(args):
    from systems.b329_split_vllm_critic.run import Split
    from types import SimpleNamespace
    rows = read(HERE / ('GENERATION_' + args.family + '.jsonl'))[args.worker::8]
    pair = SimpleNamespace(endpoint=args.endpoint, cache_salt='347:precompute')
    for row in rows:
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 120:
            break
        path = folder() / 'banks' / args.family / stem(row)
        with (folder() / 'locks' / args.family / (stem(row) + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            bank = json.loads(path.read_text()) if path.exists() else dict(id=row['id'], stages={})
            if 'refined_visual' in bank['stages']:
                assert bank['stages']['refined_visual']['request_sha256'] == row['request_sha256']
                continue
            r = row['request']
            pair.cache_salt = '347:precompute:' + args.family + ':' + row['id']
            value = Split.call(pair, 0, 'refined_visual', r['system'], r['user'], None, 512)
            bank['stages']['refined_visual'] = dict(value=value, request=r, request_sha256=row['request_sha256'], origin=dict(reused=False, precomputed_same_frozen_generator=True))
            atomic(path, bank)
    if all((folder()/'banks'/args.family/stem(row)).exists() and
           json.loads((folder()/'banks'/args.family/stem(row)).read_text())['stages'].get('refined_visual',{}).get('request_sha256')==row['request_sha256'] for row in rows):
        atomic(HERE/('GENERATION_COMPLETE_'+args.family+'_'+str(args.worker)+'.json'),dict(complete=True))


def score(args):
    import systems.b344_check_refine_candidate_pilot.run as replay
    from systems.b345_candidate_checker_retraining.critic import make_pair, source_state
    key = checker_key(args.family)
    pending = [r for r in rows_for(args.family,args.batch,args.worker)
               if not (folder()/'full'/args.family/stem(r)).exists()]
    if args.helper: pending.reverse()
    if not pending: return
    expected = json.loads((HERE / 'MANIFEST.json').read_text())['configs'][args.family]['sha256']
    assert sha(config_path(key)) == expected
    replay.HERE = folder()
    replay.VARIANTS = {VARIANT: dict(initial=['visual', 'text'], refine='visual')}
    pair = make_pair(key, 'no-online-generator-for-native-replay')
    pair.pilot_corpora = {}
    pair.pilot_static_refinements = False
    pair.pilot_checker_retrained = True
    pair.pilot_checker_view = 'vt'
    pair.pilot_config_path = config_path(key)

    def refuse(*args, **kwargs):
        if len(args) < 2 or args[1] != 'refined_visual':
            raise RuntimeError('Unexpected generation stage in checker-only replay: ' + str(args[:2]))
        raise MissingGeneration('Waiting for exact precomputed visual Edit response')

    pair.call = refuse

    def prefix(row):
        tick = time.perf_counter()
        state = source_state(pair.root, pair.adapted, row, key)
        return state, dict(wall_seconds=time.perf_counter()-tick, generated_tokens=1, view='vt')

    pair.pilot_prefill = prefix
    try:
        while pending:
            deferred = []
            for row in pending:
                if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 150:
                    return
                missing = False
                with (folder() / 'locks' / args.family / (stem(row) + '.lock')).open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if (folder() / 'full' / args.family / stem(row)).exists():
                        continue
                    try:
                        replay.process(row, args.family, pair)
                    except MissingGeneration:
                        if generation_ready(args.family):
                            raise RuntimeError('Missing visual Edit after its generation plan completed: ' + row['id'])
                        deferred.append(row)
                        missing = True
                if missing:
                    # A deferred recursive refinement closure can retain its
                    # source cache until Python collects the exception frame.
                    gc.collect()
            pending = deferred
            if pending:
                time.sleep(5)
    finally:
        pair.pool.shutdown()
        pair.cache_pool.shutdown()


def grade(args):
    from systems.b345_candidate_checker_retraining.grade import primary
    from systems.b339_complete_model_suite.teacher import primary_key
    from concurrent.futures import ThreadPoolExecutor
    rows = read(HERE / 'INPUTS.jsonl')[args.batch::4]
    gold = {r['question_id']: r for r in read(HERE / 'GOLD.jsonl')}

    def one(row):
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 120:
            return
        for f in BASE_MODELS:
            path = folder() / 'full' / f / stem(row)
            while not path.exists():
                if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 120:
                    return
                time.sleep(2)
            value = json.loads(path.read_text())
            body = value['modes'][VARIANT]['answer']
            dest = HERE / 'teacher/primary' / (primary_key(row, body) + '.json')
            primary(args.endpoint, row, gold[row['id']]['reference_answer'], body, dest)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(one, rows))
    for row in rows:
        for f in BASE_MODELS:
            body = json.loads((folder() / 'full' / f / stem(row)).read_text())['modes'][VARIANT]['answer']
            value = json.loads((HERE / 'teacher/primary' / (primary_key(row, body) + '.json')).read_text())
            assert all(type(value['judge'][k]) is bool for k in ['correct', 'factually_correct', 'complete'])
    atomic(HERE / 'teacher' / ('COMPLETE_' + str(args.batch) + '.json'), dict(complete=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['generate', 'score', 'grade'])
    p.add_argument('--family', default='q3')
    p.add_argument('--batch', type=int, default=0)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--endpoint')
    p.add_argument('--helper', action='store_true')
    args = p.parse_args()
    globals()[args.phase](args)
