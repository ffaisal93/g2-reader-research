import unittest
from systems.b347_visual_text_confirmation.common import *


class ConfirmationTests(unittest.TestCase):
    def test_complete_disjoint_question_assignment(self):
        for family in BASE_MODELS:
            ids=[r['id'] for b in range(BATCHES) for r in rows_for(family,b)]
            self.assertEqual(len(ids),2271)
            self.assertEqual(len(set(ids)),2271)

    def test_frozen_pilot_config_and_exclusions(self):
        m=json.loads((HERE/'MANIFEST.json').read_text())
        self.assertEqual(len(json.loads((HERE/'PILOT_IDS.json').read_text())),128)
        for f in BASE_MODELS:
            self.assertEqual(sha(config_path(checker_key(f))),m['configs'][f]['sha256'])
        self.assertEqual(m['independent_confirmation_questions'],2143)


if __name__=='__main__': unittest.main()
