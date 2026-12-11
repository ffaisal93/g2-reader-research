"""Generate only missing cells; development answers never contain references."""
import argparse
import fcntl
import json
import os
import random
import socket
import time
from contextlib import closing
from systems.b339_complete_model_suite.common import *


def dev_document(value):
    name = Path(str(value).removeprefix('all::')).name
    return name[:-4] if name.lower().endswith('.pdf') else name


def development_corpus(split):
    return ROOT / 'experiments/b324_clean_global_options/corpus' / split / 'all/chunks.jsonl'


def embed(worker):
    import numpy as np
    from systems.b334_bge7.retrieval import Encoder
    encoder = Encoder()
    for split in ['fit', 'cal']:
        dest = HERE / 'development_embeddings' / (split + '_' + str(worker) + '.npz')
        if dest.exists():
            continue
        chunks = read(development_corpus(split))
        rows = [r for r in read(HERE / 'DEVELOPMENT_RAW.jsonl') if r['split'] == split]
        ci = np.arange(worker, len(chunks), 8)
        qi = np.arange(worker, len(rows), 8)
        vectors = encoder.encode([chunks[int(i)]['text'] for i in ci])
        queries = encoder.encode([rows[int(i)]['question'] for i in qi], query=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.with_suffix('.tmp').open('wb') as stream:
            np.savez(stream, chunk_indices=ci, question_indices=qi, vectors=vectors, queries=queries)
        dest.with_suffix('.tmp').replace(dest)


def assemble_development():
    import numpy as np
    rows = read(HERE / 'DEVELOPMENT_RAW.jsonl')
    results = {}
    for split in ['fit', 'cal']:
        chunks = read(development_corpus(split))
        subset = [r for r in rows if r['split'] == split]
        vectors = np.empty((len(chunks), 768), dtype=np.float32)
        queries = np.empty((len(subset), 768), dtype=np.float32)
        ci, qi = set(), set()
        for i in range(8):
            z = np.load(HERE / 'development_embeddings' / (split + '_' + str(i) + '.npz'))
            vectors[z['chunk_indices']] = z['vectors']
            queries[z['question_indices']] = z['queries']
            ci.update(z['chunk_indices'].tolist())
            qi.update(z['question_indices'].tolist())
        assert len(ci) == len(chunks) and len(qi) == len(subset)
        assert np.isfinite(vectors).all() and np.isfinite(queries).all()
        np.save(HERE / 'development_embeddings' / (split + '.npy'), vectors)
        for i, row in enumerate(subset):
            allowed = {dev_document(p.get('document_id') or Path(p['path']).parent.name) for p in row['candidate_pages']}
            allowed.update(dev_document(c.get('document_id') or c['document']) for c in row['policy_chunks'])
            indices = np.array([j for j, c in enumerate(chunks) if dev_document(c.get('document_id') or c['document']) in allowed], dtype=int)
            assert len(indices), row['id']
            scores = vectors[indices] @ queries[i]
            order = np.argsort(-scores, kind='stable')[:7]
            chosen = [dict(chunks[int(indices[j])], rank=k, score=float(scores[j])) for k, j in enumerate(order, 1)]
            results[row['id']] = dict(row, dataset='development_' + split,
                allowed_documents=sorted(allowed), policy_chunks=chosen)
    dest = HERE / 'DEVELOPMENT_INPUTS.jsonl'
    dest.write_text(''.join(json.dumps(results[r['id']], ensure_ascii=False) + '\n' for r in rows))
    atomic(HERE / 'DEVELOPMENT_READY.json', dict(n=len(rows), fit=234, cal=134,
        retrieval='Question-specific BGE@7, or all available chunks for shorter sources',
        pool='Union of originally supplied image documents and originally retrieved text documents; no reference/gold evidence selection',
        input_sha256=sha(dest), unix=time.time()))


class DevBound:
    corpora = {}

    def __init__(self, row):
        import numpy as np
        self.row = row
        if row['split'] not in self.corpora:
            self.corpora[row['split']] = (read(development_corpus(row['split'])),
                np.load(HERE / 'development_embeddings' / (row['split'] + '.npy'), mmap_mode='r'))
        self.chunks, self.vectors = self.corpora[row['split']]

    def retrieve(self, query):
        import numpy as np
        from systems.b334_bge7.retrieval import Corpus, Encoder
        if Corpus.encoder is None:
            Corpus.encoder = Encoder()
        q = Corpus.encoder.encode([query], query=True)[0]
        allowed = set(self.row['allowed_documents'])
        indices = np.array([i for i, c in enumerate(self.chunks) if dev_document(c.get('document_id') or c['document']) in allowed])
        scores = self.vectors[indices] @ q
        return [dict(self.chunks[int(indices[j])], rank=k, score=float(scores[j]))
                for k, j in enumerate(np.argsort(-scores, kind='stable')[:7], 1)]


def dev_generate(row, pair, dest):
    from systems.b139_shared_prefix_controller.run import context, parse_page_ids, answer
    from systems.b104_visdom_reader.run_visdom import reader_prompt, GENERIC_QA_PROMPT, extract_sections, combine_prompt, final_answer
    from systems.b323_drvt_completion.run import parse_answer
    prompts = json.loads((ROOT / 'experiments/b324_clean_global_options/PROMPTS.json').read_text())
    value = json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'], split=row['split'], stages={}, complete=False)
    def call(key, system, user, pages=None, cap=512):
        if key not in value['stages']:
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 100:
                raise TimeoutError('Resume development generation at next stage.')
            value['stages'][key] = pair.call(0, key, system, user, pages, cap)
            atomic(dest, value)
        return value['stages'][key]['answer']
    ctx = context(row['policy_chunks'])
    q, pages = row['question'], row['candidate_pages']
    joint = call('joint', prompts['joint'], 'Question: ' + q + '\n\nRetrieved supporting text chunks:\n' + ctx, pages)
    text = call('text', prompts['text'], 'Question: ' + q + '\n\nRetrieved supporting text chunks:\n' + ctx)
    direct = call('direct', prompts['direct'], 'Question: ' + q, pages, 256)
    search = call('search', prompts['search'], 'Original question: ' + q, cap=160)
    loc = call('locate', prompts['locate'], 'Original question: ' + q + '\nEvidence request: ' + search, pages, 192)
    ids = parse_page_ids(loc, [p['id'] for p in pages]) or [p['id'] for p in pages]
    ground = call('ground', prompts['ground'], 'Question: ' + q, [p for p in pages if p['id'] in ids], 320)
    refined = call('refined', prompts['solve'], 'Original question:\n' + q + '\n\nDirect answer draft from images and supporting text:\n' + joint + '\n\nGrounded visual evidence note:\n' + ground)
    visual_user = 'Original question:\n' + q + '\n\nDirect visual answer draft:\n' + direct + '\n\nGrounded evidence note:\n' + ground
    drv = call('dr_visual', prompts['solve'], visual_user)
    if 'text_ground' not in value['stages']:
        value['retrieved_search_chunks'] = DevBound(row).retrieve(search)
        atomic(dest, value)
    note = call('text_ground', prompts['text_ground'], 'Original question:\n' + q + '\n\nEvidence request generated by B82 SEARCH:\n' + search + '\n\nRetrieved chunks:\n' + context(value['retrieved_search_chunks']))
    drvt = call('dr_visual_text', prompts['supplement'], visual_user + '\n\nSupplementary textual evidence (missing requested items only):\n' + note)
    visual = call('fusion_visual', '', reader_prompt(q, GENERIC_QA_PROMPT, 'visual'), pages)
    textual = call('fusion_text', '', reader_prompt(q, GENERIC_QA_PROMPT, 'text', ctx))
    fused = call('fusion', '', combine_prompt(q, extract_sections(visual), extract_sections(textual)), cap=1000)
    value.update(complete=True, answers=dict(joint=joint, text=text, refined=answer(refined) or joint,
        fusion=final_answer(fused).strip(), visual=direct, dr_visual=parse_answer(drv) or direct,
        dr_visual_text=parse_answer(drvt) or direct, visual_expert=extract_sections(visual)['Answer'].strip()),
        no_generation_references=True, family=pair.family)
    atomic(dest, value)


def full_worker(args):
    from systems.b334_bge7.run import Baselines
    from systems.b334_bge7.retrieval import Corpus
    from systems.b339_complete_model_suite.critic import make_pair
    rows = read(HERE / ('SMOKE_INPUTS.jsonl' if args.smoke else 'INPUTS.jsonl'))
    all_methods = missing_methods(args.family)
    methods = [m for m in all_methods if m in FIXED] if args.fixed else [m for m in all_methods if args.family != 'q3vl_32b' or m not in FIXED]
    if args.smoke:
        rows = rows[args.worker::args.workers]
    else:
        rows = rows[args.batch * args.workers + args.worker::args.batches * args.workers]
    fixed = Baselines(args.endpoint, {})
    learned = None
    if any(m in methods for m in ['check_refine', 'adaptive_refine']):
        learned = make_pair(args.family, args.endpoint)
        learned.baselines = fixed
    corpora = {}
    try:
        for row in rows:
            category = ('fixed_smoke' if args.smoke else 'fixed') if args.fixed else ('smoke' if args.smoke else 'full')
            dest = HERE / category / args.family / stem(row)
            if dest.exists():
                continue
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 240:
                break
            lock_path = HERE / 'qa_locks' / args.family / (stem(row) + '.lock')
            with lock_path.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if dest.exists():
                    continue
                if any(m in methods for m in ['dr_vt', 'adaptive_refine']):
                    if row['dataset'] not in corpora:
                        corpora[row['dataset']] = Corpus(row['dataset'])
                    fixed.indexes[row['dataset']] = corpora[row['dataset']].for_pool(row['allowed_documents'])
                    fixed.previous.indexes = fixed.indexes
                partial = HERE / 'partial' / args.family / stem(row)
                modes = json.loads(partial.read_text()) if partial.exists() else {}
                order = list(methods)
                random.Random('339:' + args.family + ':' + row['id']).shuffle(order)
                for method in order:
                    if method in modes:
                        continue
                    salt = '339:' + args.family + ':' + row['id'] + ':' + method
                    fixed.cache_salt = salt
                    if method == 'check_refine':
                        learned.cache_salt = salt
                        result = learned.scope(row)
                    elif method == 'adaptive_refine':
                        learned.cache_salt = salt
                        result = learned.execute_policy(row)
                    else:
                        result = fixed.execute(row, method)
                    for stage in result['trace']:
                        stage.pop('hidden', None)
                    result['allocated_gpus_per_request'] = MODELS[args.family]['tp'] * (2 if learned is not None else 1)
                    modes[method] = result
                    atomic(partial, modes)
                record = dict(id=row['id'], dataset=row['dataset'], family=args.family,
                    modes={m: modes[m] for m in methods} if args.fixed else modes,
                    complete=True, no_online_reference_or_teacher=True,
                    job=os.environ.get('SLURM_JOB_ID'), host=socket.gethostname(), method_order=order)
                atomic(dest, record)
                if args.fixed and set(modes) == set(all_methods):
                    atomic(HERE / ('smoke' if args.smoke else 'full') / args.family / stem(row), dict(record, modes=modes))
    finally:
        fixed.pool.shutdown(wait=True)
        if learned is not None:
            learned.pool.shutdown(wait=True)
            learned.cache_pool.shutdown(wait=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['embed', 'dev', 'full'])
    p.add_argument('--family')
    p.add_argument('--batch', type=int, default=0)
    p.add_argument('--batches', type=int, default=24)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--endpoint')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--fixed', action='store_true')
    args = p.parse_args()
    if args.phase == 'embed':
        return embed(args.worker)
    if args.phase == 'full':
        return full_worker(args)
    from systems.b331_matched_baselines.run import Baselines
    pair = Baselines(args.endpoint, {})
    pair.family = args.family
    rows = read(HERE / 'DEVELOPMENT_INPUTS.jsonl')
    if args.smoke:
        rows = [rows[0], next(r for r in rows if r['curriculum'] != rows[0]['curriculum'])]
    rows = rows[args.batch * args.workers + args.worker::args.batches * args.workers] if not args.smoke else rows[args.worker::args.workers]
    try:
        for row in rows:
            dest = HERE / 'dev' / args.family / stem(row)
            if dest.exists() and json.loads(dest.read_text()).get('complete'):
                continue
            if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 200:
                break
            pair.cache_salt = '339:dev:' + args.family + ':' + row['id']
            dev_generate(row, pair, dest)
    finally:
        pair.pool.shutdown(wait=True)


if __name__ == '__main__':
    main()
