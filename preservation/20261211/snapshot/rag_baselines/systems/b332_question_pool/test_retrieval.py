import unittest
from systems.b332_question_pool.retrieval import Corpus, PoolBM25, canonical


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.corpus = Corpus.__new__(Corpus)
        self.corpus.chunks = [dict(document='a.pdf',rank_in_document=0,text='alpha answer'),
            dict(document='b.pdf',rank_in_document=0,text='beta answer'),
            dict(document='outside.pdf',rank_in_document=0,text='needle needle needle')]
        self.corpus.documents = {'a','b','outside'}

    def test_query_cannot_escape_pool(self):
        index = self.corpus.for_pool(['a','b'])
        result = index.retrieve('needle')
        self.assertEqual([canonical(c['document']) for c in result], ['a','b'])
        self.assertEqual(index.idf, PoolBM25(self.corpus.chunks[:2]).idf)

    def test_unknown_document_fails(self):
        with self.assertRaises(AssertionError):
            self.corpus.for_pool(['missing'])

    def test_original_corpus_order_retained(self):
        result = self.corpus.for_pool(['b','a']).retrieve('unseen')
        self.assertEqual([c['document'] for c in result], ['a.pdf','b.pdf'])


if __name__ == '__main__':
    unittest.main()
