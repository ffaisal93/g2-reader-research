import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from systems.b345_candidate_checker_retraining import common as c
from systems.b344_check_refine_candidate_pilot import run as replay


class ProtocolTests(unittest.TestCase):
    def test_panels_and_training_splits_are_separate(self):
        rows = c.read(c.HERE / 'INPUTS.jsonl')
        first = c.read(c.PILOT / 'INPUTS.jsonl')
        development = c.read(c.HERE / 'DEVELOPMENT_INPUTS.jsonl')
        self.assertEqual(len(rows), 64)
        self.assertFalse({r['id'] for r in rows} & {r['id'] for r in first + development})
        self.assertEqual(sum(r['split'] == 'fit' for r in development), 234)
        self.assertEqual(sum(r['split'] == 'cal' for r in development), 134)

    def test_visual_only_prefix_really_excludes_text(self):
        row = dict(question='question', candidate_pages=[], policy_chunks=[])
        with patch('systems.b139_shared_prefix_controller.run.context', return_value='text sentinel'):
            self.assertNotIn('text sentinel', c.prefix_inputs(row, 'q3__visual_only')[1])
            self.assertIn('text sentinel', c.prefix_inputs(row, 'q3__visual_text_refinement')[1])

    def test_every_initial_and_revision_role_has_training_features(self):
        for key in c.MODELS:
            design = c.spec(key)
            self.assertTrue(set(design['initial']) <= set(c.arms(key)))
            revision = dict(joint='refined', visual='dr_visual', visual_text='dr_visual_text')[design['refine']]
            self.assertIn(revision, c.arms(key))

    def test_single_variant_uses_its_new_source_view_and_own_config(self):
        row = dict(id='unit', question='q', dataset='test', candidate_pages=[], policy_chunks=[], allowed_documents=[])

        class Pair:
            config = dict(threshold=0.)
            pilot_checker_retrained = True
            pilot_checker_view = 'v'
            pilot_corpora = {}

            def __init__(self, config):
                self.pilot_config_path = config
                self.prefills = 0

            def pilot_prefill(self, row):
                self.prefills += 1
                return {}, dict(wall_seconds=.1)

            def call(self, device, key, system, user, pages=None, cap=512):
                return dict(stage=key, answer=key, max_tokens=cap, wall_seconds=1)

            def verify(self, state, q, body, stage):
                return dict(ranking_score=1., minimum_quality=1., quality_probabilities=[1.] * 3, wall_seconds=.01)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config = folder / 'own_config.json'
            config.write_text('{}')
            pair = Pair(config)
            with patch.object(replay, 'HERE', folder), patch.object(replay, 'VARIANTS', {'visual_only': c.VARIANTS['visual_only']}), patch.object(replay, 'existing', return_value=({}, None)):
                replay.process(row, 'q3', pair)
            result = json.loads((folder / 'full/q3' / c.stem(row)).read_text())
            self.assertTrue(result['checker_retrained'])
            self.assertFalse(result['common_full_visual_text_checker'])
            self.assertEqual(result['source_config_sha256'], c.sha(config))
            self.assertEqual(result['modes']['visual_only']['answer'], 'visual')
            self.assertEqual(pair.prefills, 1)


if __name__ == '__main__':
    unittest.main()
