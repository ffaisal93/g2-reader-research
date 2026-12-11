"""Actual paired service on a fixed, outcome-independent full-suite cost panel."""
import argparse
import json
from pathlib import Path

from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, sha
from systems.b323_drvt_completion.run import read, atomic

HERE = POLICY/'target_cost'
SOURCE = ROOT/'experiments/b322_scope_fullbenchmark'
CORPUS = ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval'


def prepare():
    assert not (HERE/'COLLECTION_PROTOCOL.json').exists()
    source = {r['id']:r for r in read(SOURCE/'INPUTS.jsonl')}
    ids = json.loads((SOURCE/'COST_PANEL.json').read_text())['ids']
    counts = {}; rows = []
    for qid in ids:
        row = source[qid]
        dataset = row['dataset']
        if counts.get(dataset,0)>=4:
            continue
        counts[dataset]=counts.get(dataset,0)+1
        row['source_group_id']='historical-target-cost::'+qid
        for page in row['candidate_pages']:
            page['sha256']=sha(Path(page['path']))
        rows.append(row)
    assert len(rows)==20 and set(counts.values())=={4}
    HERE.mkdir(parents=True,exist_ok=True)
    (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (HERE/'corpus').symlink_to(CORPUS,target_is_directory=True)
    protocol=json.loads((POLICY/'fresh/COLLECTION_PROTOCOL.json').read_text())
    protocol.update(inputs_sha256=sha(HERE/'INPUTS.jsonl'),cohort='Historical full-benchmark paired cost panel; quality reported separately on all2271',
        selection='First4 per dataset in the ORIGINAL B322 fixed-hash100 cost panel; identical20 questions for all3 checkpoints. No answer outcomes or timing values used.',
        n_per_model=20,dataset_counts=counts,
        retrieval='The unchanged benchmark dataset-local global corpus/scorer used by original DR-VT. Dataset selects retrieval index only, never solver policy.',
        corpus_sha256={p.parent.name:sha(p) for p in CORPUS.glob('*/chunks.jsonl')})
    protocol['code_sha256'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    atomic(HERE/'COLLECTION_PROTOCOL.json',protocol)
    print(json.dumps(dict(cases=20,datasets=counts,nodes=15,methods=protocol['modes'])))


def collect(a):
    import systems.b328_compiled_source_policy.confirm as base
    import systems.b125_b108_all_b47.run as bm
    rows=read(HERE/'INPUTS.jsonl')
    row=rows[4*(a.task//3)+a.worker]
    protocol=json.loads((HERE/'COLLECTION_PROTOCOL.json').read_text())
    assert sha(CORPUS/row['dataset']/'chunks.jsonl')==protocol['corpus_sha256'][row['dataset']]
    original=bm.BM25
    # The common collector has a single-corpus fresh-source default. Bind its
    # index factory to this case's unchanged historical benchmark corpus.
    bm.BM25=lambda _unused:original(row['dataset'])
    base.HERE=HERE
    base.collect(a)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--model');a=p.parse_args()
    prepare() if a.phase=='prepare' else collect(a)
