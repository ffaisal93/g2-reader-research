import unittest
from systems.b346_matched_warm_timing.common import METHODS, MODELS, assigned
from systems.b346_matched_warm_timing.run import execution


class TimingTests(unittest.TestCase):
    def test_every_model_covers_same64_questions_exactly_once(self):
        expected = None
        for family in MODELS:
            ids = [r['id'] for b in range(4) for r in assigned(family, b)]
            self.assertEqual(len(ids), 64)
            self.assertEqual(len(set(ids)), 64)
            if expected is None: expected = set(ids)
            self.assertEqual(set(ids), expected)

    def test_warm_and_measured_calls_are_distinct_and_not_reused(self):
        class Backend:
            def __init__(self): self.calls = []
            def execute(self, row, method):
                self.calls.append((method, self.cache_salt))
                return dict(trace=[], wall_seconds=1)
            def scope(self, row): return self.execute(row, 'check_refine')
            def execute_policy(self, row): return self.execute(row, 'adaptive_refine')
        fixed = Backend(); learned = Backend(); row = dict(id='unit')
        for phase in ['warm', 'measured']:
            for method in METHODS: execution(row, method, phase, 'q3', fixed, learned)
        calls = fixed.calls + learned.calls
        self.assertEqual(len(calls), 14)
        self.assertEqual(len(set(salt for _, salt in calls)), 14)


if __name__ == '__main__':
    unittest.main()
