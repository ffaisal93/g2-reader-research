"""Verify native-code provenance, complete outputs and offline labels."""
import hashlib
import json
import math
import subprocess
import time

from systems.b338_g2_author_qwen3vl32b.worker import (
    ROOT, HERE, FAMILY, METHODS, atomic, read, stem,
)


def main():
    rows = read(HERE / 'INPUTS.jsonl')
    other = read(ROOT / 'experiments/b337_g2_qwen3vl32b/INPUTS.jsonl')
    assert len(rows) == 2271 and len({r['id'] for r in rows}) == 2271
    assert [(r['id'], r['question']) for r in rows] == [
        (r['id'], r['question']) for r in other
    ]
    hashes = json.loads((HERE / 'SOURCE_SHA256.json').read_text())
    for name, expected in hashes.items():
        assert hashlib.sha256((HERE / 'upstream' / name).read_bytes()).hexdigest() == expected, name
    assert not subprocess.check_output(
        ['git', '-C', str(HERE / 'upstream'), 'status', '--porcelain'], text=True
    ).strip()
    mapping = json.loads((HERE / 'teacher/PRIMARY_MAP.json').read_text())
    assert len(mapping) == len(rows) * len(METHODS)
    failures = {m: 0 for m in METHODS}
    parse_failures = {m: 0 for m in METHODS}
    for row in rows:
        graph = json.loads((HERE / 'graph_ready' / stem(row)).read_text())
        assert graph['id'] == row['id'] and graph['nodes'] > 0
        assert graph['source_only'] and graph['author_core_unchanged']
        record = json.loads((HERE / 'full' / FAMILY / stem(row)).read_text())
        assert record['id'] == row['id'] and record['complete']
        assert record['no_online_reference_or_teacher']
        assert set(record['modes']) == set(METHODS)
        for method, value in record['modes'].items():
            assert isinstance(value['answer'], str)
            assert value['no_online_reference_or_teacher']
            assert math.isfinite(value['wall_seconds']) and value['wall_seconds'] >= 0
            assert value['answer'] == (value['native_prediction'] or '')
            failures[method] += bool(value['native_failure'])
            parse_failures[method] += bool(value['output_parse_failed'])
            uid = mapping[FAMILY + '::' + method + '::' + row['id']]
            label = json.loads((HERE / 'teacher/primary' / (uid + '.json')).read_text())
            assert label.get('finish_reason', 'stop') == 'stop'
            assert all(isinstance(label['judge'][k], bool) for k in (
                'correct', 'factually_correct', 'complete'
            ))
            if not value['answer'].strip():
                assert not any(label['judge'][k] for k in (
                    'correct', 'factually_correct', 'complete'
                ))
    for i in range(8):
        assert json.loads((HERE / 'teacher' / ('COMPLETE_' + str(i) + '.json')).read_text())['valid']
    atomic(HERE / 'FINAL_AUDIT.json', dict(
        complete=True, questions=len(rows), repetitions=len(METHODS),
        upstream_source_files_verified=len(hashes), upstream_source_unchanged=True,
        same_questions_as_adapted_run=True, native_parsed_answers_only=True,
        reference_free_online=True, native_failures=failures,
        output_parse_failures=parse_failures,
        code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT / 'systems/b338_g2_author_qwen3vl32b').glob('*.py')},
        unix=time.time(),
    ))


if __name__ == '__main__':
    main()
