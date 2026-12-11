"""Freeze transitive sources and policies only after measured native calibration."""
import ast,hashlib,json,tarfile,time
from pathlib import Path
from systems.b156_native_source_clean_policy.reserve import ROOT,HERE
from systems.b156_native_source_clean_policy.native import atomic,read

def closure(paths):
    pending=list(paths);seen=set()
    while pending:
        p=Path(pending.pop())
        if p in seen or not p.is_file():continue
        seen.add(p)
        if p.suffix!='.py':continue
        for node in ast.walk(ast.parse(p.read_text())):
            mods=[]
            if isinstance(node,ast.Import):mods=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:
                mods=[node.module]+[node.module+'.'+a.name for a in node.names]
            for mod in mods:
                if mod.startswith(('systems.','experiments.')):
                    q=ROOT/Path(*mod.split('.')).with_suffix('.py')
                    if q.exists():pending.append(q)
    return seen

def main():
    assert not (HERE/'frozen/FINAL_FREEZE.json').exists()
    cal=json.loads((HERE/'calibration_serving/RESULTS.json').read_text())
    assert cal['all_model_point_targets_met'],'No new confirmation before measured calibration passes all models'
    assert not list((HERE/'confirmation/timing').glob('*/*.json'))
    assert (HERE/'splits/confirmation/INGESTION_READY.json').exists()
    assert len(read(HERE/'splits/confirmation/generation.jsonl'))==200
    paths=closure([*(ROOT/'systems/b156_native_source_clean_policy').glob('*.py'),
        ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py'])
    paths.update((HERE/'frontier').glob('*'))
    heads={}
    for family in ['q3','q35','gemma4_e4b']:
        head=json.loads((HERE/'calibrated'/family/'selected.json').read_text())
        p=HERE/'frozen'/family/'selected.json';atomic(p,head);paths.add(p);heads[family]=head
        if head['adapter_path']:paths.update(x for x in Path(head['adapter_path']).iterdir() if x.is_file())
    paths.update(HERE/name for name in ['RESERVATION.json','INITIAL_EXCLUSIONS.json','CONSUMED_TEST_LOCK.json','EXPERIMENT_SPEC.json','SOURCE_SEPARATION_CORRECTION.json','SOURCE_CACHE_REUSE.json','FINAL_PRIOR_SOURCE_AUDIT.json','OPPORTUNISTIC_ROOT_POLICY_AMENDMENT.json','ROOT_SOURCE_CONTEXT_AMENDMENT.json','PRE_QA_DATA_INTEGRITY.json','UNICODE_JSONL_READER_FIX.json','SHORT_JOB_RESUMPTION.json'])
    for name in ['SOURCE_ANNOTATION_REPAIR.json','SOURCE_ANNOTATION_REPAIR_VERIFIED.json',
                 'DEVELOPMENT_CANDIDATE_REVIEW.json','NATIVE_OUTPUT_COMPLETION_AUDIT.json',
                 'CLAIM_BOUNDARIES.json','RELATED_WORK_RECHECK.json',
                 'data/AUDIT.json','data/fit.jsonl']:
        if (HERE/name).exists():paths.add(HERE/name)
    for family in heads:
        for p in [HERE/'data'/(family+'_calibration.jsonl'),
                  HERE/'checkpoints'/family/'RUN.json',
                  HERE/'checkpoints'/family/'adapter/TRAINING_RESULT.json']:
            if p.exists():paths.add(p)
    stamp=time.time();hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    native=HERE/'splits/confirmation'
    data_paths=[native/'generation.jsonl',native/'source_questions.jsonl',native/'diagnostic.jsonl',native/'corpus/all/chunks.jsonl',native/'pdf_manifest.jsonl']
    value=dict(frozen_unix=stamp,models=heads,serving_artifact_sha256=hashes,
        native_data_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in data_paths},
        native_generation_sha256=hashlib.sha256((native/'generation.jsonl').read_bytes()).hexdigest(),
        native_questions_sha256=hashlib.sha256((native/'source_questions.jsonl').read_bytes()).hexdigest(),
        measured_calibration=cal,confirmation_outcomes_used=False,
        all_source_and_question_splits_reserved_before_new_answers=True,
        test_references_and_text_corpus_frozen_before_answers=True,
        first_failed_confirmation_permanently_excluded=True,
        unchanged_final_success_criterion=True,online_teacher=False)
    with tarfile.open(HERE/'frozen/SOURCE_AND_POLICY_ARCHIVE.tar.gz','w:gz') as archive:
        for p in sorted(paths):archive.add(p,arcname=str(p.relative_to(ROOT)))
    value['source_policy_archive_sha256']=hashlib.sha256((HERE/'frozen/SOURCE_AND_POLICY_ARCHIVE.tar.gz').read_bytes()).hexdigest()
    atomic(HERE/'frozen/FINAL_FREEZE.json',value)
    print(json.dumps(dict(frozen_source_artifacts=len(paths),native_test_answers_generated=False)),flush=True)

if __name__=='__main__':main()
