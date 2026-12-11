"""Does actual passage support improve a cheap value gate? No new generations.

FIT-source CV selects the same learners as B164. Added observables use only
the question, generated draft, retrieved passages/scores, and cross-retriever
document-membership comparisons. Source IDs are never encoded as features.
"""
import copy, hashlib, json, re, time
from pathlib import Path
import numpy as np
from systems.b164_cheap_first_native.collect import HERE as CHEAP, SOURCE, ROOT
from systems.b156_native_source_clean_policy.native import read, atomic

HERE = ROOT / 'experiments/b176_retrieval_support_value'
STOP = set('the a an and or of to in on for is are was were be by with from as at this that it its which what how does do did have has can'.split())


def words(text): return [w for w in re.findall(r'[a-z0-9]+', text.lower()) if w not in STOP]
def coverage(a, b): return len(a & b) / max(1, len(a))


def support(row, answer):
    q = set(words(row['question'])); a = set(words(answer))
    chunks = row['original_chunks']; tokens = [set(words(c['text'])) for c in chunks]
    union = set().union(*tokens)
    visual = {p['document_id'] for p in row['candidate_pages']}
    matched = [i for i, c in enumerate(chunks) if c['document_id'] in visual]
    same_union = set().union(*(tokens[i] for i in matched))
    scores = np.asarray([max(0., float(c['score'])) for c in chunks])
    normal = scores / max(float(scores.sum()), 1e-9)
    nums = set(re.findall(r'\d+(?:\.\d+)?', answer))
    raw = '\n'.join(c['text'] for c in chunks).lower()
    num_source = set(re.findall(r'\d+(?:\.\d+)?', raw))
    def bigrams(text):
        t = words(text); return set(zip(t, t[1:]))
    ab = bigrams(answer); qb = bigrams(row['question'])
    source_bigrams = set().union(*(bigrams(c['text']) for c in chunks))
    v = [coverage(q, union), coverage(a, union), coverage(q, a), coverage(a, q),
         coverage(q, same_union), coverage(a, same_union),
         max(coverage(q, t) for t in tokens), max(coverage(a, t) for t in tokens),
         np.mean([coverage(a, t) for t in tokens]), np.std([coverage(a, t) for t in tokens]),
         coverage(ab, source_bigrams), coverage(qb, source_bigrams),
         min(20, len(nums)), coverage(nums, num_source), bool(nums),
         len(matched)/max(1,len(chunks)), sum(normal[i] for i in matched),
         normal[0], normal[0]-normal[1], float(-np.sum(normal*np.log(np.maximum(normal,1e-9)))),
         min(100, len(q)), min(300,len(a)),
         float(bool(answer.strip()) and answer.lower().strip() in raw),
         float(any(t in answer.lower() for t in ['not found','not provided','cannot determine','insufficient']))]
    out = np.asarray(v, dtype=np.float32)
    assert out.shape == (24,) and np.isfinite(out).all()
    return out


def main():
    HERE.mkdir(exist_ok=True)
    teacher = HERE / 'teacher'
    if not teacher.exists(): teacher.symlink_to(CHEAP/'teacher', target_is_directory=True)
    for split in ['fit', 'calibration']:
        rows = {r['id']: r for r in read(SOURCE/'splits'/split/'generation.jsonl')}
        for family in ['q3','q35','gemma4_e4b']:
            folder = HERE/'candidates'/split/family; folder.mkdir(parents=True, exist_ok=True)
            for path in sorted((CHEAP/'candidates'/split/family).glob('*.json')):
                record = json.loads(path.read_text()); row = rows[record['id']]
                extension = support(row,record['answer'])
                # Poison all outer source/reference metadata. The exact vector
                # must stay unchanged; only actual retrieved IDs are compared.
                poison = copy.deepcopy(row); poison.update(document_id='NO_GOLD', reference='NO_REFERENCE',source_group_id='NO_GROUP')
                assert np.array_equal(extension,support(poison,record['answer']))
                target = folder/path.name
                if not target.exists(): target.symlink_to(path)
                if not target.with_suffix('.npz').exists():
                    with np.load(path.with_suffix('.npz')) as old:
                        np.savez_compressed(target.with_suffix('.npz'),hidden=old['hidden'],uncertainty=old['uncertainty'],
                            metadata=np.concatenate([old['metadata'],extension]))
    atomic(HERE/'EXPERIMENT_SPEC.json',dict(new_generation_calls=0,new_teacher_calls=0,confirmation_used=False,
        added_observables=24,old_metadata_features=11,raw_source_IDs_encoded=False,outer_gold_metadata_poison_invariance=True,
        selection='Same B164 FIT source-group CV learner grid; add passage support and retrieval diagnostics; development threshold only.',
        scope='CPU feature ablation and forecast; no actual cascade cost or independent quality claim.'))
    import systems.b164_cheap_first_native.train as training
    training.HERE = HERE
    training.main()


if __name__=='__main__': main()
