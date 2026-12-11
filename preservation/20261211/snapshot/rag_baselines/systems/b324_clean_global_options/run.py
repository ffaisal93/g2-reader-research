"""Train/CAL-only actual strong-option coverage, never benchmark error fitting."""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from systems.b323_drvt_completion.run import read, atomic, sha

ROOT = Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
HERE = ROOT / 'experiments/b324_clean_global_options'
PREP = ROOT / 'experiments/b322_scope_fullbenchmark/next_sourceview_preparation'
FAMILIES = ['q3', 'q35', 'gemma4_e4b']
ARMS = ['joint', 'text', 'refined', 'fusion', 'visual', 'dr_visual', 'dr_visual_text', 'visual_expert']


def prepare():
    from systems.b183_joint_cheap_control.run import BASE, VISUAL_PRIORITY
    from systems.b126_b116_text_supplement.run import SOLVER, BASE_SYSTEM, TEXT_SYSTEM
    from systems.b82_modular_agent.build_datasets import PROMPTS
    from systems.b23_evidence_family_sft.run import SYSTEM
    assert not (HERE / 'MANIFEST.json').exists()
    HERE.mkdir(parents=True, exist_ok=True)
    gold = {}
    for name in ['b286_representative_training_actors', 'b298_expanded_source_calibration']:
        gold.update({r['question_id']: r for r in read(ROOT / 'experiments' / name / 'DIAGNOSTIC.jsonl')})
    rows = []
    for split in ['fit', 'cal']:
        for r in read(PREP / split / 'INPUTS.jsonl'):
            rows.append(dict(id=r['id'], question=r['question'], candidate_pages=r['candidate_pages'],
                             policy_chunks=r['global_chunks'], scoped_chunks=r['scoped_chunks'],
                             source_group_id=r['source_group_id'], curriculum=r['curriculum'], split=split))
        dest = HERE / 'corpus' / split / 'all'
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'chunks.jsonl').symlink_to(PREP / split / 'corpus/all/chunks.jsonl')
    assert len(rows) == 368 and len({r['id'] for r in rows}) == 368
    benchmark = read(ROOT / 'experiments/b322_scope_fullbenchmark/INPUTS.jsonl')
    assert not {r['id'] for r in rows} & {r['id'] for r in benchmark}
    audit = json.loads((PREP / 'PREPARATION.json').read_text())
    assert not audit['fit_CAL_source_overlap'] and not audit['benchmark_source_overlap']
    for r in rows:
        assert gold[r['id']]['question'] == r['question']
    def write(p, values):
        p.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values))
    write(HERE / 'INPUTS.jsonl', rows)
    write(HERE / 'DIAGNOSTIC.jsonl', [dict(question_id=r['id'], question=r['question'], reference_answer=gold[r['id']]['reference_answer'], split=r['split']) for r in rows])
    prompts = dict(PROMPTS, joint=VISUAL_PRIORITY, text=BASE, direct=SYSTEM,
                   solve=BASE_SYSTEM, text_ground=TEXT_SYSTEM, supplement=SOLVER)
    atomic(HERE / 'PROMPTS.json', prompts)
    for name in ['frontier', 'logs', 'teacher/primary']:
        (HERE / name).mkdir(parents=True, exist_ok=True)
    atomic(HERE / 'MANIFEST.json', dict(n=368, fit=234, calibration=134, families=FAMILIES,
        arms=ARMS, input_sha256=sha(HERE / 'INPUTS.jsonl'), prompts_sha256=sha(HERE / 'PROMPTS.json'),
        source_preparation_sha256=sha(PREP / 'PREPARATION.json'),
        no_benchmark_questions_sources_or_outcomes_for_fitting=True,
        no_new_question_generation=True, no_base_QA_weight_updates=True, no_online_teacher=True,
        purpose='Actual global-source-view J/T/R and strong fusion1000/DR-V/DR-VT outputs; later signed realized-gain supervision, including harms.',
        same_recipe_for_all_models=True, source_view_limit='Pools are smaller than benchmark; charts remain known one-image public TRAIN examples.',
        teacher_role='Offline labels only; validation/fresh confirmation required before promotion.',
        quality_retention='Do not replace frozen SCOPE or fixed strong baselines unless source-held development floors pass; fresh confirmation before claiming cross-model success.',
        corpus_sha256={s: sha(HERE / 'corpus' / s / 'all/chunks.jsonl') for s in ['fit', 'cal']},
        budgets=dict(joint=512, text=512, direct=256, search=160, locate=192, ground=320, solve=512, text_ground=512, fusion_readers=512, fusion=1000)))
    atomic(HERE / 'STATE.json', dict(phase='wait_for_full_DRVT_comparison', generate_jobs=[], grade_jobs=[], smoke_jobs=[], smoke_passed=False, counts={}))


def generate(a):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b138_state_aware_cascade.rollout import context, answer
    from systems.b82_modular_agent.run_modular_eval import parse_page_ids
    from systems.b104_visdom_reader.run_visdom import reader_prompt, GENERIC_QA_PROMPT, extract_sections, combine_prompt, final_answer
    from systems.b323_drvt_completion.run import parse_answer
    import systems.b125_b108_all_b47.run as bm
    rows = read(HERE / 'INPUTS.jsonl')
    rows = rows[:8] if a.smoke else rows
    rows = rows[a.shard_index::48]
    folder = HERE / 'records' / a.family
    def path(r):
        return folder / (hashlib.sha256(r['id'].encode()).hexdigest() + '.json')
    rows = [r for r in rows if not path(r).exists() or not json.loads(path(r).read_text()).get('complete')]
    if not rows:
        return
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    assert sha(HERE / 'INPUTS.jsonl') == manifest['input_sha256'] and sha(HERE / 'PROMPTS.json') == manifest['prompts_sha256']
    prompts = json.loads((HERE / 'PROMPTS.json').read_text())
    reader = Reader(a.family, a.model)
    indexes = {}
    for r in rows:
        dest = path(r)
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 150:
            break
        identity = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
        v = json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'], family=a.family, split=r['split'], input_sha256=identity, stages={}, complete=False)
        assert v['input_sha256'] == identity
        def call(k, system, user, pages=None, cap=512):
            if k not in v['stages']:
                if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 100:
                    raise TimeoutError('Checkpoint before allocation end.')
                v['stages'][k] = reader.generate(system, user, pages, cap=cap)[0]
                atomic(dest, v)
            return v['stages'][k]['answer']
        try:
            ctx = context(r['policy_chunks'])
            joint = call('joint', prompts['joint'], 'Question: ' + r['question'] + '\n\nRetrieved supporting text chunks:\n' + ctx, r['candidate_pages'])
            text = call('text', prompts['text'], 'Question: ' + r['question'] + '\n\nRetrieved supporting text chunks:\n' + ctx)
            direct = call('direct', prompts['direct'], 'Question: ' + r['question'], r['candidate_pages'], 256)
            search = call('search', prompts['search'], 'Original question: ' + r['question'], cap=160)
            loc = call('locate', prompts['locate'], 'Original question: ' + r['question'] + '\nEvidence request: ' + search, r['candidate_pages'], 192)
            ids = parse_page_ids(loc, [p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
            ground = call('ground', prompts['ground'], 'Question: ' + r['question'], [p for p in r['candidate_pages'] if p['id'] in ids], 320)
            refined = call('refined', prompts['solve'], 'Original question:\n' + r['question'] + '\n\nDirect answer draft from images and supporting text:\n' + joint + '\n\nGrounded visual evidence note:\n' + ground)
            visual_user = 'Original question:\n' + r['question'] + '\n\nDirect visual answer draft:\n' + direct + '\n\nGrounded evidence note:\n' + ground
            drv = call('dr_visual', prompts['solve'], visual_user)
            if 'search_chunks' not in v:
                if r['split'] not in indexes:
                    assert sha(HERE / 'corpus' / r['split'] / 'all/chunks.jsonl') == manifest['corpus_sha256'][r['split']]
                    bm.CHUNKS = HERE / 'corpus' / r['split']
                    indexes[r['split']] = bm.BM25('all')
                v['search_chunks'] = indexes[r['split']].retrieve(search)
                atomic(dest, v)
            note = call('text_ground', prompts['text_ground'], 'Original question:\n' + r['question'] + '\n\nEvidence request generated by B82 SEARCH:\n' + search + '\n\nRetrieved chunks:\n' + context(v['search_chunks']))
            drvt = call('dr_visual_text', prompts['supplement'], visual_user + '\n\nSupplementary textual evidence (missing requested items only):\n' + note)
            fv = call('fusion_visual', '', reader_prompt(r['question'], GENERIC_QA_PROMPT, 'visual'), r['candidate_pages'])
            ft = call('fusion_text', '', reader_prompt(r['question'], GENERIC_QA_PROMPT, 'text', ctx))
            fused = call('fusion', '', combine_prompt(r['question'], extract_sections(fv), extract_sections(ft)), cap=1000)
        except TimeoutError:
            break
        v.update(complete=True, answers=dict(joint=joint, text=text, refined=answer(refined) or joint,
                 visual=direct, dr_visual=parse_answer(drv), dr_visual_text=parse_answer(drvt),
                 visual_expert=extract_sections(fv)['Answer'].strip(), fusion=final_answer(fused).strip()),
                 no_reference_seen_by_generation=True, no_QA_adapter=True, collection_time_not_actual_parallel_service=True)
        assert set(v['answers']) == set(ARMS)
        atomic(dest, v)
        print(json.dumps(dict(id=r['id'], family=a.family, split=r['split'], complete=True)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['prepare', 'generate'])
    p.add_argument('--family', choices=FAMILIES)
    p.add_argument('--model')
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    prepare() if a.phase == 'prepare' else generate(a)
