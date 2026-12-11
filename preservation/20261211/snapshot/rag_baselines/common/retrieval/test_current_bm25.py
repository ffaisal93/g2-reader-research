import unittest
from unittest.mock import patch
from common.retrieval.current_bm25 import CurrentBM25
from systems.b332_question_pool.retrieval import Corpus


class CurrentTests(unittest.TestCase):
    def test_original_and_generated_queries_share_question_scope(self):
        corpus=Corpus.__new__(Corpus)
        corpus.chunks=[dict(document='inside.pdf',text='allowed evidence',rank_in_document=0),
                       dict(document='outside.pdf',text='needle needle needle',rank_in_document=0)]
        corpus.documents={'inside','outside'}
        with patch('common.retrieval.current_bm25.official_pools',return_value={
            'q':dict(dataset='sample',documents=['inside'],question='needle')}):
            index=CurrentBM25()
        index.corpora={'sample':corpus}
        self.assertEqual(index.retrieve('q')[0]['document'],'inside.pdf')
        self.assertEqual(index.retrieve('q','needle generated search')[0]['document'],'inside.pdf')
        with self.assertRaises(KeyError):index.retrieve('missing','needle')


if __name__=='__main__':unittest.main()
