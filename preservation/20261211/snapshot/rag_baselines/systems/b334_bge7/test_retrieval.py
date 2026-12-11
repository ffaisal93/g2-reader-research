import unittest
import numpy as np
from systems.b334_bge7.retrieval import select


class RetrievalTest(unittest.TestCase):
    def test_seven_candidates_never_escape_pool(self):
        chunks=[dict(document='allowed.pdf',rank_in_document=i,text=str(i)) for i in range(9)]
        chunks.append(dict(document='outside.pdf',rank_in_document=0,text='outside'))
        vectors=np.array([[i/10,0] for i in range(9)]+[[100,0]],dtype=np.float32)
        result=select(chunks,vectors,np.array([1,0],dtype=np.float32),['allowed'])
        self.assertEqual(len(result),7)
        self.assertTrue(all(r['document']=='allowed.pdf' for r in result))
        self.assertEqual([r['rank_in_document'] for r in result],[8,7,6,5,4,3,2])

    def test_stable_ties(self):
        chunks=[dict(document='a.pdf',rank_in_document=i,text='') for i in range(9)]
        result=select(chunks,np.ones((9,2),np.float32),np.ones(2,np.float32),['a'])
        self.assertEqual([r['rank_in_document'] for r in result],list(range(7)))


if __name__=='__main__':unittest.main()
