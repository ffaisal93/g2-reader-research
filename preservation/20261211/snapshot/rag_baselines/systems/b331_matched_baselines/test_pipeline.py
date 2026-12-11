"""No-GPU checks of the actual baseline dependency schedule and source routing."""
import threading
import types
import unittest
from unittest.mock import patch
from systems.b331_matched_baselines.run import Baselines


def module(**kwargs):
    return types.SimpleNamespace(**kwargs)


class PipelineTest(unittest.TestCase):
    def test_empty_edit_returns_direct_draft(self):
        modules = {
            'systems.b138_state_aware_cascade.runner': module(DIRECT='direct'),
            'systems.b136_text_only_rag.run': module(SYSTEM='text direct'),
            'systems.b139_shared_prefix_controller.run': module(
                context=lambda chunks: 'evidence',
                PROMPTS=dict(search='search', locate='locate', ground='ground'),
                parse_page_ids=lambda text, ids: ids),
            'systems.b126_b116_text_supplement.run': module(
                BASE_SYSTEM='visual solve', SOLVER='text solve', TEXT_SYSTEM='text ground'),
        }
        row = dict(question='Which value?', dataset='test',
                   candidate_pages=[dict(id='p1')], policy_chunks=[])
        index = module(retrieve=lambda query: [])
        pair = Baselines('unused', {'test': index})
        try:
            with patch.dict('sys.modules', modules):
                for method in ['dr_v', 'dr_vt']:
                    for edited in ['', '   ', 'final_answer: []', 'final_answer: corrected']:
                        with self.subTest(method=method, edited=edited):
                            def call(device, stage, system, user, pages=None, cap=512):
                                body = edited if stage == 'solve' else 'original draft' if stage == 'direct_visual' else 'evidence'
                                return dict(stage=stage, answer=body)
                            pair.call = call
                            result = pair.execute(row, method)
                            expected = 'corrected' if edited.endswith('corrected') else 'original draft'
                            self.assertEqual(result['answer'], expected)
        finally:
            pair.pool.shutdown(wait=True)

    def test_complete_dags_and_source_routing(self):
        modules = {
            'systems.b138_state_aware_cascade.runner': module(DIRECT='direct'),
            'systems.b136_text_only_rag.run': module(SYSTEM='text direct'),
            'systems.b139_shared_prefix_controller.run': module(context=lambda c: '|'.join(x['text'] for x in c),
                PROMPTS=dict(search='search', locate='locate', ground='ground'), parse_page_ids=lambda s, ids: ['p2']),
            'systems.b126_b116_text_supplement.run': module(BASE_SYSTEM='visual solve', SOLVER='missing only solve', TEXT_SYSTEM='text ground'),
            'systems.b323_drvt_completion.run': module(parse_answer=lambda s: s.removeprefix('final_answer: ')),
        }
        row = dict(id='example', dataset='test', question='Which value?', candidate_pages=[dict(id='p1'), dict(id='p2')], policy_chunks=[dict(text='original-question evidence')])
        queries = []
        class Index:
            def retrieve(self, query):
                queries.append(query)
                return [dict(text='SEARCH evidence')]
        pair = Baselines('unused', {'test': Index()})
        calls = []
        direct_started, search_started = threading.Event(), threading.Event()
        ground_started, text_started = threading.Event(), threading.Event()
        method = ''
        def call(device, stage, system, user, pages=None, cap=512):
            calls.append(dict(stage=stage, system=system, user=user, pages=pages, cap=cap))
            if stage == 'direct_visual' and method.startswith('dr_'):
                direct_started.set()
                self.assertTrue(search_started.wait(2), 'SEARCH must overlap the draft')
            if stage == 'search':
                search_started.set()
                self.assertTrue(direct_started.wait(2))
            if method == 'dr_vt' and stage == 'ground':
                ground_started.set()
                self.assertTrue(text_started.wait(2), 'text grounding must overlap the visual branch')
            if stage == 'text_ground':
                text_started.set()
                self.assertTrue(ground_started.wait(2))
            body = 'request terms' if stage == 'search' else 'final_answer: result' if stage == 'solve' else stage
            return dict(stage=stage, answer=body, output_tokens=1, finish_reason='stop')
        pair.call = call
        try:
            with patch.dict('sys.modules', modules):
                for method in ['visual_rag', 'text_rag', 'dr_v', 'dr_vt']:
                    calls.clear()
                    result = pair.execute(row, method)
                    self.assertEqual(len(result['trace']), dict(visual_rag=1, text_rag=1, dr_v=5, dr_vt=6)[method])
                    self.assertGreater(result['wall_seconds'], 0)
                    if method == 'text_rag':
                        self.assertIsNone(calls[0]['pages'])
                        self.assertIn('original-question evidence', calls[0]['user'])
                    if method.startswith('dr_'):
                        self.assertEqual(result['answer'], 'result')
                        self.assertEqual(next(c['pages'] for c in calls if c['stage'] == 'ground'), [dict(id='p2')])
                        self.assertEqual(calls[-1]['stage'], 'solve')
                        self.assertEqual(calls[-1]['cap'], 512)
                    if method == 'dr_vt':
                        self.assertEqual(queries, ['request terms'])
                        self.assertEqual(calls[-1]['system'], 'missing only solve')
                        self.assertIn('Supplementary textual evidence', calls[-1]['user'])
                        self.assertIn('SEARCH evidence', next(c['user'] for c in calls if c['stage'] == 'text_ground'))
        finally:
            pair.pool.shutdown(wait=True)


if __name__ == '__main__':
    unittest.main()
