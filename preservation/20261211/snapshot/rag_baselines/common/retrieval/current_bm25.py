"""Current BM25 entry point: question-specific document access is mandatory.

Historical experiment modules remain immutable for reproducibility. New callers
should use CurrentBM25.retrieve(question_id, query), including generated SEARCH
queries. There is deliberately no dataset-wide fallback.
"""
import argparse
import json
from pathlib import Path
from systems.b332_question_pool.retrieval import Corpus, canonical, official_pools

ROOT = Path(__file__).resolve().parents[2]


class CurrentBM25:
    def __init__(self):
        self.pools = official_pools()
        self.corpora = {}
        self.active_key = None
        self.active_index = None

    def retrieve(self, question_id, query=None):
        if question_id not in self.pools:
            raise KeyError('Unknown question ID; refusing unscoped retrieval: ' + str(question_id))
        record = self.pools[question_id]
        dataset, documents = record['dataset'], record['documents']
        if dataset not in self.corpora:
            self.corpora[dataset] = Corpus(dataset)
        pool_key = dataset, tuple(documents)
        if self.active_key != pool_key:
            self.active_index = self.corpora[dataset].for_pool(documents)
            self.active_key = pool_key
        chunks = self.active_index.retrieve(record['question'] if query is None else query)
        assert all(canonical(c['document']) in documents for c in chunks)
        return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question-id', required=True)
    parser.add_argument('--query', help='Optional generated SEARCH query; scope remains that of question-id.')
    args = parser.parse_args()
    print(json.dumps(dict(question_id=args.question_id, scope='question_specific',
        chunks=CurrentBM25().retrieve(args.question_id,args.query)),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
