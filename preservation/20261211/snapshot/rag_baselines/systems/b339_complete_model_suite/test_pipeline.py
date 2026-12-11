"""CPU checks for dependency gating, coverage, route rules and score features."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from systems.b339_complete_model_suite.common import *
from systems.b339_complete_model_suite import workflow


class PipelineTests(unittest.TestCase):
    def test_author_run_is_a_hard_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            state = {}
            with patch.object(workflow, 'DEPENDENCY', Path(folder)), patch.object(workflow, 'queue', side_effect=AssertionError('GPU scheduler queried before dependency')):
                self.assertFalse(workflow.step(state, []))
            self.assertEqual(state['phase'], 'waiting_for_global_graph_experiment')

    def test_full_and_development_shards_cover_each_question_once(self):
        for family in MODELS:
            for phase, batches, n in [('full', 48, 2271), ('fixed', 48, 2271), ('features', 8, 368), ('dev', 12, 368)]:
                rows = [dict(id=str(i)) for i in range(n)]
                output = [r['id'] for i in range(batches) for r in workflow.assigned(
                    dict(phase=phase, family=family, batch=i, batches=batches), rows)]
                self.assertEqual(len(output), n)
                self.assertEqual(len(set(output)), n)

    def test_existing_planning_is_not_generated_again_for_dr_route(self):
        from types import SimpleNamespace
        from systems.b339_complete_model_suite.critic import visual_from_existing_plan
        calls = []
        def call(device, stage, system, user, pages=None, cap=512):
            calls.append(stage)
            return dict(stage=stage, answer='a supported draft' if stage == 'direct_visual' else 'Answer: final answer')
        pair = SimpleNamespace(call=call)
        row = dict(question='q', candidate_pages=[])
        observed = dict(trace=[dict(stage='search', answer='request'), dict(stage='ground', answer='source facts')])
        result = visual_from_existing_plan(pair, row, observed)
        self.assertEqual(calls, ['direct_visual', 'solve'])
        self.assertTrue(result['reused_existing_search_locate_ground'])

    def test_a_tree_can_select_any_of_the_five_actions(self):
        from systems.b327_full_information_policy.run import tree_fit, tree_predict
        from systems.b328_compiled_source_policy.policy import resolve
        for action in range(5):
            x = np.zeros((64, 41)); x[32:, 19] = 1
            utility = np.zeros((64, 5)); utility[:32, 0] = 1; utility[32:, action] = 2
            tree = tree_fit(x, utility, 1)
            actual = tree_predict(tree, x)
            self.assertTrue(np.all(actual[32:] == action))
            if action:
                self.assertIsNone(resolve(tree, {}))
                self.assertEqual(resolve(tree, {19: 1}), action)

    def test_features_match_the_original_41_feature_definition(self):
        from systems.b339_complete_model_suite.critic import features_from_execution
        from systems.b324_clean_global_options.postfit import observed_features
        row = dict(question='q', candidate_pages=[dict(path='/tmp/doc/image.png', document_id='doc')],
            policy_chunks=[dict(document='doc')])
        h0, h1 = np.arange(8).astype(float), np.arange(8).astype(float)+1
        traces = [dict(stage='joint', answer='J'), dict(stage='text', answer='T'),
            dict(stage='critic_0', quality_probabilities=[.9, .8, .7], ranking_score=1., hidden=h0.tolist()),
            dict(stage='critic_1', quality_probabilities=[.2, .3, .4], ranking_score=0., hidden=h1.tolist())]
        actual = features_from_execution(row, dict(trace=traces), 0.)
        expected = observed_features(row, dict(joint='J', text='T', refined=''),
            lambda arm: ([.9, .8, .7], 1.) if arm == 'joint' else ([.2, .3, .4], 0.),
            lambda arm: h0 if arm == 'joint' else h1, 0.)[2]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (41,))

    def test_duplicate_answers_reuse_one_checker_state(self):
        from systems.b339_complete_model_suite.critic import features_from_execution
        row = dict(question='q', candidate_pages=[dict(path='/tmp/doc/x', document_id='doc')],
            policy_chunks=[dict(document='doc')])
        result = dict(trace=[dict(stage='joint', answer='same'), dict(stage='text', answer='same'),
            dict(stage='critic_0', quality_probabilities=[.8]*3, ranking_score=.5, hidden=[1., 2.])])
        self.assertTrue(np.isfinite(features_from_execution(row, result, 0.)).all())

    def test_json_strings_may_contain_unicode_line_separators(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'rows.jsonl'
            path.write_text(json.dumps(dict(text='a\u2028b'), ensure_ascii=False)+'\n')
            self.assertEqual(read(path), [dict(text='a\u2028b')])

    def test_development_document_ids_preserve_the_full_arxiv_number(self):
        from systems.b339_complete_model_suite.run import dev_document
        self.assertEqual(dev_document('all::1911.03154'), '1911.03154')
        self.assertEqual(dev_document('/papers/1911.03154.pdf'), '1911.03154')
        self.assertNotEqual(dev_document('1911.03154'), dev_document('1911.99999'))

    def test_readout_calibration_and_policy_fitting_end_to_end_on_cpu(self):
        import systems.b339_complete_model_suite.common as common
        import systems.b339_complete_model_suite.teacher as teacher
        import systems.b339_complete_model_suite.postfit as post
        family, rng, rows = 'q35_4b', np.random.default_rng(18), []
        with tempfile.TemporaryDirectory(prefix='b339_postfit_') as directory:
            here = Path(directory)
            folder = here/'training'/family
            (folder/'adapter').mkdir(parents=True)
            (folder/'adapter/adapter_model.safetensors').write_bytes(b'synthetic test marker')
            for i in range(368):
                bodies = {a: f'{a}_{i}' for a in ARMS}
                hidden = rng.normal(size=(4, 8))
                quality = (hidden[:, :3] > 0).astype(int)
                quality[:, 0] *= quality[:, 1]*quality[:, 2]
                row = dict(id=f'fake_{i}', question='synthetic question', split='fit' if i < 234 else 'cal',
                    source_group_id=f'fake_group_{i}', answers=bodies,
                    supervision_enabled={a: True for a in ARMS[:4]},
                    quality={a: quality[j].tolist() for j, a in enumerate(ARMS[:4])},
                    candidate_pages=[dict(path='/tmp/fake/x', document_id='fake')], policy_chunks=[dict(document='fake')])
                rows.append(row)
                dest = here/'features'/family/stem(row)
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez(dest.with_suffix('.npz'), adapted=hidden, frozen=hidden*.8)
                dest.write_text(json.dumps(dict(arm_indices={a: j for j, a in enumerate(ARMS[:4])},
                    feature_sha256=sha(dest.with_suffix('.npz')))))
                actor = here/'dev'/family/stem(row)
                actor.parent.mkdir(parents=True, exist_ok=True)
                stages = {k: dict(wall_seconds=.05) for k in ['joint', 'text', 'refined', 'fusion', 'direct',
                    'search', 'locate', 'ground', 'text_ground', 'dr_visual', 'dr_visual_text', 'fusion_visual', 'fusion_text']}
                actor.write_text(json.dumps(dict(complete=True, answers=bodies, stages=stages)))
                for j, arm in enumerate(ARMS):
                    dest = here/'development_teacher'/family/'primary'/(teacher.primary_key(row, bodies[arm])+'.json')
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(json.dumps(dict(judge={k: bool(quality[j % 4, c]) for c, k in enumerate(KEYS)})))
            with patch.object(common, 'HERE', here), patch.object(post, 'HERE', here), patch.object(teacher, 'training_rows', return_value=rows):
                post.main(family)
            policy = json.loads((here/'frozen'/(family+'_policy.json')).read_text())
            self.assertEqual(len(policy['candidate_trees']), 11)
            self.assertTrue((here/'frozen'/(family+'_FROZEN.json')).exists())


if __name__ == '__main__':
    unittest.main()
