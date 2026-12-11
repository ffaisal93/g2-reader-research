"""Restore the missing historical DR-VT algorithm in the native-HF panel.

Only text grounding and the missing-only preserving solve are new calls.
Completed B322 visual drafts and SEARCH/LOCATE/GROUND are immutable inputs.
This is an algorithm-matched native rerun, not historical vLLM reproduction.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import time
from pathlib import Path

ROOT = Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
HERE = ROOT / 'experiments/b323_drvt_completion'
OLD = ROOT / 'experiments/b322_scope_fullbenchmark'
FAMILIES = ['q3', 'q35', 'gemma4_e4b']


def read(p):
    # JSON strings may contain literal Unicode paragraph/line separators.
    # Only physical JSONL newlines delimit records.
    with Path(p).open() as stream:
        return [json.loads(s) for s in stream if s.strip()]


def atomic(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_answer(raw):
    found = re.search(r'final_answer\s*:\s*(.*)', raw, re.I | re.S)
    text = (found.group(1) if found else raw).strip()
    return text[1:-1].strip() if text.startswith('[') and text.endswith(']') else text


def prepare():
    from systems.b126_b116_text_supplement.run import SOLVER, TEXT_SYSTEM
    assert not (HERE / 'MANIFEST.json').exists(), 'Do not replace the frozen addition.'
    HERE.mkdir(parents=True, exist_ok=True)
    state = json.loads((OLD / 'STATE.json').read_text())
    assert state['labels_remaining'] == 0 and all(v == 2271 for v in state['counts'].values())
    for name in ['INPUTS.jsonl', 'DIAGNOSTIC.jsonl']:
        shutil.copyfile(OLD / name, HERE / name)
    for name in ['logs', 'frontier', 'teacher/primary']:
        (HERE / name).mkdir(parents=True, exist_ok=True)
    (HERE / 'TEXT_PROMPT.txt').write_text(TEXT_SYSTEM)
    (HERE / 'SOLVER_PROMPT.txt').write_text(SOLVER)
    corpora = ROOT / 'experiments/b109_visdom_b47_generic_2271/retrieval'
    manifest = dict(questions=2271, families=FAMILIES, algorithm='Original B126 regenerated_text512 DR-VT',
                    inherited='Exact B322 native visual draft256, SEARCH160, LOCATE192, GROUND320',
                    new_calls='Original TEXT_SYSTEM512 then original missing-only preserving SOLVER512',
                    retrieval='Original dataset-local BM25 corpus/scorer; each model cached SEARCH query; top5',
                    backend='Native HF BF16 SDPA, no adapter; same as B322 controls',
                    historical_vllm_reproduction=False, references_only_in_offline_grading=True,
                    full_benchmark_results_for_diagnosis_only_not_training_or_threshold_selection=True,
                    source_results_sha256=sha(OLD / 'RESULTS.json'), inputs_sha256=sha(HERE / 'INPUTS.jsonl'),
                    prompts=dict(text=sha(HERE / 'TEXT_PROMPT.txt'), solve=sha(HERE / 'SOLVER_PROMPT.txt')),
                    corpus_hashes={p.parent.name: sha(p) for p in corpora.glob('*/chunks.jsonl')},
                    code_sha256={str(p.relative_to(ROOT)): sha(p) for p in (ROOT / 'systems/b323_drvt_completion').glob('*.py')},
                    fixed_nodes_per_family=6, workers_per_node=8, allocation_minutes=15)
    atomic(HERE / 'MANIFEST.json', manifest)
    atomic(HERE / 'STATE.json', dict(phase='prepared', generate_jobs=[], grade_jobs=[], counts={}))
    (HERE / 'RESULTS.md').write_text('# Missing DR-VT comparison\n\nPending full2271 per model. '
        'Original historical DR-VT algorithm, rerun in the separate B322 native-HF setting; '
        'historical vLLM scores remain unchanged.\n')


def generate(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b125_b108_all_b47.run import BM25
    from systems.b138_state_aware_cascade.rollout import context
    rows = read(HERE / 'INPUTS.jsonl')
    rows = rows[:8] if args.smoke else rows
    rows = rows[args.shard_index::48]
    folder = HERE / 'records' / args.family
    def path(r):
        return folder / (hashlib.sha256(r['id'].encode()).hexdigest() + '.json')
    rows = [r for r in rows if not path(r).exists() or not json.loads(path(r).read_text()).get('complete')]
    if not rows:
        return
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    assert all(sha(ROOT / p) == expected for p, expected in manifest['code_sha256'].items())
    assert sha(HERE / 'INPUTS.jsonl') == manifest['inputs_sha256']
    prompts = {k: (HERE / name).read_text() for k, name in [('text', 'TEXT_PROMPT.txt'), ('solve', 'SOLVER_PROMPT.txt')]}
    assert all(hashlib.sha256(v.encode()).hexdigest() == manifest['prompts'][k] for k, v in prompts.items())
    reader = Reader(args.family, args.model)
    indexes = {}
    for r in rows:
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 150:
            break
        dest = path(r)
        oldpath = OLD / 'records' / args.family / dest.name
        old = json.loads(oldpath.read_text())
        assert old['complete'] and old['id'] == r['id']
        stages = old['stages']
        draft, search, ground = (stages[k]['answer'] for k in ['visual_rag', 'search', 'ground'])
        v = json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'], family=args.family,
                dataset=r['dataset'], source_record_sha256=sha(oldpath), complete=False, stages={})
        assert v['source_record_sha256'] == sha(oldpath)
        if 'chunks' not in v:
            d = r['dataset']
            if d not in indexes:
                corpus = ROOT / 'experiments/b109_visdom_b47_generic_2271/retrieval' / d / 'chunks.jsonl'
                assert sha(corpus) == manifest['corpus_hashes'][d]
                indexes[d] = BM25(d)
            v['chunks'] = indexes[d].retrieve(search)
            assert len(v['chunks']) == 5
            atomic(dest, v)
        def call(key, system, user):
            if key not in v['stages']:
                if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 90:
                    raise TimeoutError('Allocation guard; checkpoint retained.')
                value = reader.generate(system, user, cap=512)[0]
                v['stages'][key] = value
                atomic(dest, v)
            return v['stages'][key]['answer']
        try:
            text = call('text_ground', prompts['text'], 'Original question:\n{}\n\nEvidence request generated by B82 SEARCH:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'], search, context(v['chunks'])))
            raw = call('solve', prompts['solve'], 'Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}\n\nSupplementary textual evidence (missing requested items only):\n{}'.format(r['question'], draft, ground, text))
        except TimeoutError:
            break
        v.update(answer=parse_answer(raw), complete=True, reference_used_by_generation=False,
                 inherited_visual_answer=old['answers']['b116_visual'], host=socket.gethostname(),
                 job=os.environ.get('SLURM_JOB_ID'), no_new_full_pipeline_timing_claim=True)
        atomic(dest, v)
        print(json.dumps(dict(id=r['id'], family=args.family, complete=True)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['prepare', 'generate'])
    p.add_argument('--family', choices=FAMILIES)
    p.add_argument('--model')
    p.add_argument('--shard-index', type=int)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    prepare() if a.phase == 'prepare' else generate(a)
