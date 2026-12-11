"""Current vLLM transport, original baseline algorithms, measured complete DAGs."""
import argparse
import hashlib
import json
import os
import random
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/b332_question_pool'
SOURCE = ROOT / 'experiments/b330_scope_deployment'
FAMILIES = ['q3', 'q35', 'gemma4_e4b']
METHODS = ['text_rag', 'visdom', 'dr_vt', 'compiled']


def read(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stem(row):
    return hashlib.sha256(row['id'].encode()).hexdigest() + '.json'


class Baselines:
    def __init__(self, endpoint, indexes):
        from systems.b331_matched_baselines.run import Baselines as Previous
        self.previous = Previous(endpoint, indexes)
        self.endpoint, self.indexes, self.pool = endpoint, indexes, self.previous.pool
        self.cache_salt = ''

    def call(self, device, stage, system, user, pages=None, cap=512):
        from systems.b329_split_vllm_critic.run import Split
        return Split.call(self, device, stage, system, user, pages, cap)

    def execute(self, row, method):
        if method == 'compiled':
            from systems.b330_scope_deployment.collect import clean
            self.scope.cache_salt = self.cache_salt
            return clean(self.scope.execute_policy(row))
        if method != 'visdom':
            self.previous.cache_salt = self.cache_salt
            return self.previous.execute(row, method)
        from systems.b328_compiled_source_policy.serve import Pair
        return Pair.fusion(self, row)


def prepare():
    for name in ['logs', 'frontier', 'full', 'smoke', 'teacher/primary']:
        (HERE / name).mkdir(parents=True, exist_ok=True)
    source = SOURCE / 'FULL_INPUTS.jsonl'
    rows = read(source)
    from systems.b332_question_pool.prepare import corrected_inputs
    rows = corrected_inputs(rows)
    assert len(rows) == 2271 and len({r['id'] for r in rows}) == 2271
    smoke = [next(r for r in rows if r['dataset'] == dataset)
             for dataset in sorted({r['dataset'] for r in rows})]
    for name, data in [('INPUTS.jsonl', rows), ('SMOKE_INPUTS.jsonl', smoke)]:
        path = HERE / name
        if path.exists():
            assert read(path) == data
        else:
            path.write_text(''.join(json.dumps(row) + '\n' for row in data))
    frozen = json.loads((SOURCE / 'FROZEN_SERVING.json').read_text())
    for path, checksum in frozen['code_sha256'].items():
        assert sha(ROOT / path) == checksum, path
    protocol = dict(questions_per_model=2271, families=FAMILIES, methods=METHODS,
        n_shards=192, n_tasks=144, workers_per_node=4,
        input_sha256=sha(HERE / 'INPUTS.jsonl'), smoke_input_sha256=sha(HERE / 'SMOKE_INPUTS.jsonl'),
        b330_serving_sha256=sha(SOURCE / 'FROZEN_SERVING.json'), profile=frozen['profile'],
        retrieval='Question-specific allowed documents for all text queries; BM25 local statistics; original-question top5 for text/VisDoM, SEARCH top5 for DR-VT; visual pages unchanged.',
        corpus_sha256={str(p.relative_to(ROOT)): sha(p) for p in (ROOT / 'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/chunks.jsonl')},
        caps=dict(direct=256, search=160, locate=192, ground=320, text_ground=512, solve=512),
        schedule='Direct draft overlaps SEARCH. After SEARCH, visual LOCATE->GROUND overlaps DR-VT text retrieval/GROUND. SOLVE waits for all required branches.',
        timing='Warm complete method execution, including image preparation, HTTP calls, retrieval and parsing. No generated-stage or answer reuse. Each method uses an independent cache salt. One generator GPU active; unchanged native critic on second GPU for SCOPE-C, idle during other methods.',
        warmup='All four methods on first assigned input; distinct warm/measurement cache salts. Then one measurement per method per question, fixed shuffled method order.',
        no_training_or_policy_changes=True, pool_manifest_sha256=sha(HERE / 'POOLS.json'), scope_c_pending=False, no_online_references=True,
        comparison='Compare with unchanged B330 fusion and B331 text_rag/dr_vt. Only retrieval pool/statistics change. Fixed retrieval preparation excluded from historical and corrected direct-request timing; DR-VT retrieval included.',
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in list((ROOT / 'systems/b332_question_pool').glob('*.py')) + [ROOT / 'systems/b331_matched_baselines/run.py', ROOT / 'systems/b125_b108_all_b47/run.py'] + list((HERE / 'frontier').glob('*'))})
    target = HERE / 'PROTOCOL.json'
    if target.exists():
        assert json.loads(target.read_text()) == protocol
    else:
        atomic(target, protocol)


def collect(args):
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text())
    for path, checksum in protocol['code_sha256'].items():
        assert sha(ROOT / path) == checksum, path
    for path, checksum in protocol['corpus_sha256'].items():
        assert sha(ROOT / path) == checksum, path
    frozen = json.loads((SOURCE / 'FROZEN_SERVING.json').read_text())
    assert sha(SOURCE / 'FROZEN_SERVING.json') == protocol['b330_serving_sha256']
    for path, checksum in frozen['code_sha256'].items():
        assert sha(ROOT / path) == checksum, path
    source = HERE / ('SMOKE_INPUTS.jsonl' if args.smoke else 'INPUTS.jsonl')
    assert sha(source) == protocol['smoke_input_sha256' if args.smoke else 'input_sha256']
    family = FAMILIES[args.task % 3]
    shard = args.worker if args.smoke else 4 * (args.task // 3) + args.worker
    rows = read(source)[shard::4 if args.smoke else protocol['n_shards']]
    folder = HERE / ('smoke' if args.smoke else 'full') / family
    missing = [row for row in rows if not (folder / stem(row)).exists()]
    if not missing:
        return
    from systems.b332_question_pool.retrieval import Corpus
    corpora = {d: Corpus(d) for d in {r['dataset'] for r in missing}}
    pair = Baselines(args.endpoint, {})
    from systems.b330_scope_deployment.collect import make_pair
    pair.scope = make_pair(family, args.model, 'split', args.endpoint)
    def execute(row, method, phase):
        pair.cache_salt = '332:' + phase + ':' + family + ':' + row['id'] + ':' + method
        pair.previous.indexes = pair.indexes
        return pair.execute(row, method)
    try:
        pair.indexes[missing[0]['dataset']] = corpora[missing[0]['dataset']].for_pool(missing[0]['allowed_documents'])
        for method in METHODS:
            execute(missing[0], method, 'warm')
        for row in missing:
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 240:
                break
            pair.indexes[row['dataset']] = corpora[row['dataset']].for_pool(row['allowed_documents'])
            order = list(METHODS)
            random.Random('332:' + family + ':' + row['id']).shuffle(order)
            values = {method: execute(row, method, 'measured') for method in order}
            atomic(folder / stem(row), dict(id=row['id'], dataset=row['dataset'], family=family,
                complete=True, modes=values, order=order, host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'),
                protocol_sha256=sha(HERE / 'PROTOCOL.json'), no_online_reference_or_teacher=True))
            print(json.dumps(dict(id=row['id'], family=family, complete=True, smoke=args.smoke)), flush=True)
    finally:
        pair.pool.shutdown(wait=True)
        pair.scope.pool.shutdown(wait=True)
        pair.scope.cache_pool.shutdown(wait=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['prepare', 'collect'])
    p.add_argument('--task', type=int)
    p.add_argument('--worker', type=int)
    p.add_argument('--endpoint')
    p.add_argument('--model')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    prepare() if a.phase == 'prepare' else collect(a)
