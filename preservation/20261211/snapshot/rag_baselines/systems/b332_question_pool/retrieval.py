"""Source-only question-pool BM25; local corpus statistics, unchanged tokenizer."""
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from systems.b125_b108_all_b47.run import BM25, CHUNKS

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {'paper_tab': 'paper_tab/paper_tab.csv', 'feta_tab': 'feta_tab/feta_tab.csv',
            'scigraphqa': 'scigraphvqa/scigraphqa.csv', 'spiqa': 'spiqa/spiqa.csv', 'slidevqa': 'slidevqa/slidevqa.csv'}


def canonical(document):
    return Path(document).stem


def official_pools():
    """No answer/target fields are read into the retrieval mapping."""
    result = {}
    for dataset, relative in DATASETS.items():
        with (ROOT / 'benchmarks/VisDoM_official' / relative).open(newline='') as stream:
            for row in csv.DictReader(stream):
                raw = row['q_id']
                uid = raw if raw.startswith(('scgqa_', dataset + '_')) else dataset + '_' + raw
                assert uid not in result, uid
                result[uid] = dict(dataset=dataset, question=row['question'],
                                   documents=sorted(set(canonical(d) for d in ast.literal_eval(row['documents']))))
    assert len(result) == 2271, len(result)
    return result


class PoolBM25(BM25):
    def __init__(self, chunks):
        # Reuse the frozen BM25 implementation verbatim, including stable tie order.
        # Its constructor reads a path, so build the identical statistics directly.
        import math
        from collections import Counter
        import numpy as np
        self.chunks = chunks
        assert chunks, 'Empty allowed corpus'
        self.postings = defaultdict(list)
        df, lengths = Counter(), []
        for i, chunk in enumerate(chunks):
            words = chunk['text'].split()
            lengths.append(len(words))
            for word, freq in Counter(words).items():
                self.postings[word].append((i, freq))
                df[word] += 1
        n = len(chunks)
        self.lengths = np.asarray(lengths, dtype=np.float64)
        average = float(self.lengths.mean())
        assert average > 0 and df
        raw = {w: math.log(n - f + .5) - math.log(f + .5) for w, f in df.items()}
        mean = sum(raw.values()) / len(raw)
        self.idf = {w: v if v >= 0 else .25 * mean for w, v in raw.items()}
        self.norm = 1.5 * (1 - .75 + .75 * self.lengths / average)


class Corpus:
    def __init__(self, dataset):
        self.chunks = [json.loads(line) for line in (CHUNKS / dataset / 'chunks.jsonl').open()]
        self.documents = {canonical(c['document']) for c in self.chunks}

    def for_pool(self, documents):
        allowed = set(documents)
        missing = allowed - self.documents
        assert not missing, ('Allowed documents absent from frozen chunks', sorted(missing))
        selected = [c for c in self.chunks if canonical(c['document']) in allowed]
        return PoolBM25(selected)
