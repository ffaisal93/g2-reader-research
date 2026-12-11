"""Outcome-blind source confirmation for the frozen computation policy.

No confirmation example is used for fitting, threshold selection or replacement
after student outcomes. Native papers use real split-local visual retrieval;
charts retain the explicitly disclosed known-region curriculum.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.parse
import urllib.request

from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, sha
from systems.b156_native_source_clean_policy.native import read, write, atomic
from systems.b156_native_source_clean_policy.reserve import norm, qnorm, OLD as PUBLIC, HERE as NATIVE

HERE = POLICY / 'fresh'


def digest(text):
    return hashlib.sha256(('328-source-only::' + text).encode()).hexdigest()


def reserve():
    assert (POLICY / 'FROZEN.json').exists()
    assert not (HERE / 'RESERVATION.json').exists(), 'Never silently resample.'
    HERE.mkdir(exist_ok=True)
    import systems.b197_fresh_native_reserve.capacity as capacity
    capacity.HERE = HERE
    pools, blocked, questions = capacity.main()
    prior = json.loads((ROOT / 'experiments/b318_fresh_adaptive_confirmation/RESERVATION.json').read_text())
    files = [Path(p) for p in prior['source_files']]
    files += [ROOT / 'experiments' / name / 'INPUTS.jsonl' for name in [
        'b318_fresh_adaptive_confirmation', 'b322_scope_fullbenchmark', 'b324_clean_global_options']]
    files.append(ROOT / 'experiments/b318_fresh_adaptive_confirmation/source_questions.jsonl')
    for path in dict.fromkeys(files):
        for row in read(path):
            questions.add(qnorm(row.get('question', '')))
            values = [row] + sum([row.get(k, []) for k in ['candidate_pages', 'policy_chunks', 'original_chunks', 'scoped_chunks']], [])
            for value in values:
                document = norm(str(value.get('document_id') or value.get('document') or '').removeprefix('all::'))
                if document:
                    blocked.add(document)
    # Conservative: withhold every document in the recent development source
    # libraries, even if a particular chunk was never supplied to a student.
    for split in ['fit', 'cal']:
        path = ROOT / 'experiments/b324_clean_global_options/corpus' / split / 'all/chunks.jsonl'
        for chunk in read(path):
            document = norm(str(chunk.get('document_id') or chunk.get('document') or '').removeprefix('all::'))
            if document:
                blocked.add(document)
    selected, used, available = [], set(), {}
    for stratum in ['figure_or_table', 'prose']:
        eligible = {d: [r for r in rr if qnorm(r['question']) not in questions]
                    for d, rr in pools[stratum].items() if d not in blocked and d not in used}
        eligible = {d: rr for d, rr in eligible.items() if rr}
        available[stratum] = dict(papers=len(eligible), questions=sum(map(len, eligible.values())))
        assert len(eligible) >= 16, available
        for document in sorted(eligible, key=digest)[:16]:
            row = min(eligible[document], key=lambda r: digest(document + '::' + r['source_question_key']))
            selected.append(dict(row, id='fresh328_' + digest(document + '::' + row['source_question_key'])[:24],
                                 source_group_id=document, cascade_split='confirmation'))
            used.add(document)
    split_lookup = {}
    for label, path in [('train', PUBLIC / 'native_qasper/qasper-train-v0.3.json'),
                        ('dev', PUBLIC / 'native_qasper/qasper-dev-v0.3.json'),
                        ('test', NATIVE / 'public_metadata/qasper-test-v0.3.json')]:
        for paper in json.loads(path.read_text()).values():
            for question in paper['qas']:
                split_lookup[question['question_id']] = label
    for row in selected:
        row['public_split'] = split_lookup[row['source_question_key']] if row['dataset'] == 'qasper_native' else 'test'
    from systems.b270_human_chart_training.prepare import bucket
    charts_root = ROOT / 'experiments/b270_human_chart_training'
    raw = json.loads((charts_root / 'data/train_human.json').read_text())
    blocked_names = {p.name for p in (charts_root / 'images').glob('*')}
    blocked_names |= {r['chart_id'] for r in read(ROOT / 'experiments/b318_fresh_adaptive_confirmation/charts/source_questions.jsonl')}
    blocked_names.add('two_col_5396.png')
    charts, names = [], set()
    for label in ['arithmetic', 'counting', 'comparison', 'lookup_or_other']:
        options = sorted((r for r in raw if bucket(r['query']) == label and
            qnorm(r['query']) not in questions and r['imgname'] not in blocked_names),
            key=lambda r: digest(r['imgname'] + '::' + r['query']))
        count = 0
        for row in options:
            if row['imgname'] in names:
                continue
            names.add(row['imgname'])
            charts.append(dict(id='fresh328_chart_' + digest(row['imgname'] + '::' + row['query'])[:24],
                chart_id=row['imgname'], question=row['query'], reference_answer=str(row['label']),
                sampling_bucket=label, public_split='train', reference_origin='official_human_train',
                cascade_split='confirmation'))
            count += 1
            if count == 4:
                break
        assert count == 4
    diagnostic = [dict(question_id=r['id'], question=r['question'], reference_answer=r['reference_answer'],
                      stratum=r.get('stratum', 'chart')) for r in selected + charts]
    native = [{k: v for k, v in r.items() if k != 'reference_answer'} for r in selected]
    write(HERE / 'source_questions.jsonl', native)
    write(HERE / 'splits/confirmation/source_questions.jsonl', native)
    write(HERE / 'splits/confirmation/diagnostic.jsonl', diagnostic[:32])
    write(HERE / 'diagnostic.jsonl', diagnostic)
    write(HERE / 'charts/source_questions.jsonl', [{k: v for k, v in r.items() if k != 'reference_answer'} for r in charts])
    atomic(HERE / 'RESERVATION.json', dict(unix=time.time(), native=32, chart=16,
        strata={'figure_or_table':16, 'prose':16, 'known_chart':16}, available_before_reservation=available,
        blocked_papers=len(blocked), blocked_question_strings=len(questions),
        source_files=[str(p) for p in dict.fromkeys(files)],
        frozen_policy_sha256=sha(POLICY / 'FROZEN.json'),
        fixed_hash_sampling_only=True, no_student_answers_or_grades_used=True,
        no_confirmation_inputs_for_training_or_calibration=True,
        chart_is_known_region_not_full_retrieval_benchmark=True,
        no_outcome_driven_replacements=True, byte_separation_required_before_generation=True,
        full_historical_benchmark_remains_separate=True,
        source_code_sha256=sha(Path(__file__))))
    print(json.dumps(dict(reserved_native=32, reserved_charts=16, available=available)), flush=True)


def download():
    reservation = json.loads((HERE / 'RESERVATION.json').read_text())
    assert sha(POLICY / 'FROZEN.json') == reservation['frozen_policy_sha256']
    import systems.b156_native_source_clean_policy.download as base
    base.HERE = HERE
    base.main()
    pdfs = read(HERE / 'PDF_DOWNLOADS.jsonl')
    assert len(pdfs) == 32
    old_hashes = set()
    for path in (ROOT / 'experiments').glob('*/PDF_DOWNLOADS.jsonl'):
        for row in read(path):
            if 'sha256' in row:
                old_hashes.add(row['sha256'])
    assert len({r['sha256'] for r in pdfs}) == 32
    assert not old_hashes & {r['sha256'] for r in pdfs}, 'Source byte duplicate: withhold before any student execution.'
    for row in pdfs:
        assert sha(HERE / 'pdf' / (row['document_id'] + '.pdf')) == row['sha256']
    # A source-only recovery may leave every PDF already cached. The historical
    # downloader writes its ready marker only after a new network transfer.
    atomic(HERE / 'CONFIRMATION_DOWNLOAD_READY.json', dict(documents=32,
        document_ids=sorted(r['document_id'] for r in pdfs),
        no_student_answers_on_confirmation=True, all_pdf_bytes_verified=True))
    charts_root = ROOT / 'experiments/b270_human_chart_training'
    commit = json.loads((charts_root / 'DOWNLOAD_METADATA.json').read_text())['commit']
    image_paths = list((charts_root / 'images').glob('*.png'))
    image_paths += list((ROOT / 'experiments/b318_fresh_adaptive_confirmation/charts/images').glob('*.png'))
    blocked = {sha(p) for p in image_paths}
    def one(row):
        assert Path(row['chart_id']).name == row['chart_id']
        target = HERE / 'charts/images' / row['chart_id']
        if not target.exists():
            url = 'https://raw.githubusercontent.com/vis-nlp/ChartQA/' + commit + '/' + urllib.parse.quote('ChartQA Dataset/train/png/' + row['chart_id'])
            with urllib.request.urlopen(url, timeout=60) as response:
                body = response.read()
            assert body.startswith(b'\x89PNG\r\n\x1a\n')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        fingerprint = sha(target)
        assert fingerprint not in blocked, 'Duplicate chart image: withhold before student execution.'
        return dict(row, image=dict(path=str(target), sha256=fingerprint, bytes=target.stat().st_size))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        charts = list(pool.map(one, read(HERE / 'charts/source_questions.jsonl')))
    assert len({r['image']['sha256'] for r in charts}) == 16
    write(HERE / 'charts/human_sources.jsonl', charts)
    atomic(HERE / 'BYTE_SEPARATION.json', dict(native_papers=32, charts=16,
        no_old_PDF_hash_overlap=True, no_old_chart_hash_overlap=True,
        policy_frozen_before_source_reservation=True, no_student_generation_yet=True))
    import systems.b156_native_source_clean_policy.native as native
    native.HERE = HERE
    native.prepare('confirmation')


def native_phase(phase, shard=None):
    import systems.b156_native_source_clean_policy.native as base
    base.HERE = HERE
    base.extract('confirmation', shard) if phase == 'extract' else base.finalize('confirmation')


def retrieve():
    import systems.b156_native_source_clean_policy.retrieve as base
    base.HERE = HERE
    base.main()


def finalize():
    assert (HERE / 'BYTE_SEPARATION.json').exists()
    native_phase('finalize')
    rows = read(HERE / 'charts/human_sources.jsonl')
    documents = []
    for row in rows:
        image = row['image']
        text = subprocess.check_output([str(ROOT.parent / 'envs/b75_tesseract/bin/tesseract'), image['path'], 'stdout'],
            text=True, stderr=subprocess.DEVNULL, env={**os.environ, 'OMP_THREAD_LIMIT':'1',
                'TESSDATA_PREFIX':str(ROOT.parent / 'envs/b75_tesseract/share/tessdata')})
        document = 'chart::' + image['sha256']
        documents.append(dict(document_id=document, document=document, text=text.strip(), row=row,
                              text_method='tesseract_chart_image'))
    chunks = read(HERE / 'splits/confirmation/corpus/all/chunks.jsonl')
    for document in documents:
        for start in range(0, max(1, len(document['text'])), 2700):
            chunks.append(dict(document_id=document['document_id'], document=document['document'],
                chunk_id=document['document_id'] + '::chunk-' + str(start // 2700),
                rank_in_document=start // 2700, text=document['text'][start:start+3000], text_method=document['text_method']))
    write(HERE / 'corpus/all/chunks.jsonl', chunks)
    from systems.b125_b108_all_b47 import run as bm
    from systems.b156_native_source_clean_policy.native import retrieve_chunks
    bm.CHUNKS = HERE / 'corpus'
    index = bm.BM25('all')
    generation = read(HERE / 'splits/confirmation/generation.jsonl')
    for document in documents:
        row = document['row']
        image = row['image']
        generation.append(dict(row, source_group_id=document['document_id'], dataset='chartqa_human_train',
            stratum='chart', candidate_pages=[dict(id='image_1', path=image['path'], sha256=image['sha256'],
                document_id=document['document_id'], page_index=0)]))
    for row in generation:
        row.pop('reference_answer', None)
        row.pop('answers', None)
        row['policy_chunks'] = retrieve_chunks(index, row['question'])
        row['original_chunks'] = row['policy_chunks']
        row['policy_chunk_source'] = 'Original-question global BM25 across all fresh native and chart sources; never scoped to target/visual documents.'
    assert len(generation) == 48 and all('reference_answer' not in row for row in generation)
    write(HERE / 'INPUTS.jsonl', generation)
    atomic(HERE / 'INPUT_PROTOCOL.json', dict(native_questions=32, known_chart_questions=16,
        chunks=len(chunks), native_visual_retrieval='Actual ColQwen2 top5 pages from target plus9 hash-selected source-disjoint distractor papers; no gold evidence pages.',
        native_limit='Small closed source pools and document-conditioned human questions; not the full VisDoM retrieval benchmark.',
        chart_limit='One known source image; source transfer check, not a chart retrieval benchmark.',
        text='Original-question global BM25 top5 across the combined48-source native/chart corpus.',
        images_text_and_pixels_identical_for_every_checkpoint_and_method=True,
        benchmark_not_used_for_this_confirmation=True,
        source_inputs_sha256=sha(HERE / 'INPUTS.jsonl'),
        policy_sha256=sha(POLICY / 'FROZEN.json'),
        no_quality_outcomes_consumed_during_acquisition=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['reserve', 'download', 'extract', 'retrieve', 'finalize'])
    parser.add_argument('--shard', type=int)
    args, rest = parser.parse_known_args()
    if args.phase == 'reserve':
        reserve()
    elif args.phase == 'download':
        download()
    elif args.phase == 'extract':
        native_phase('extract', args.shard)
    elif args.phase == 'finalize':
        finalize()
    else:
        import sys
        sys.argv = [sys.argv[0]] + rest
        retrieve()
