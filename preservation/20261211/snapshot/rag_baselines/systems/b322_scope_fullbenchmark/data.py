"""Frozen full-suite transfer of SCOPE; no benchmark-dependent fitting."""
import hashlib,json,re,time
from collections import Counter
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b322_scope_fullbenchmark'
FAMILIES=['q3','q35','gemma4_e4b']
ARMS=['visual_rag','text_rag','joint','text','refined','b116_visual','fusion','fusion1000','scope']
NAMES=dict(visual_rag='Visual RAG',text_rag='Text RAG',joint='Joint image-text draft',text='Text proposal (512)',refined='Always planned joint-draft reference',b116_visual='Draft-Refine visual (B116)',fusion='VisDoM matched fusion (512)',fusion1000='VisDoM matched fusion (1000)',scope='SCOPE')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def normalized(q):return re.sub(r'\W+',' ',q.casefold()).strip()
def prepare():
    assert not (HERE/'FROZEN.json').exists(),'Never overwrite the frozen experiment.'
    src=ROOT/'experiments/b131_multifamily_base/data/questions.jsonl';rows=read(src)
    diagnostic=ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl';gold={r['id']:r for r in read(diagnostic)}
    assert len(rows)==len(gold)==2271 and len({r['id'] for r in rows})==2271
    clean=[]
    for r in rows:
        assert len(r['candidate_pages'])==len(r['visdom_chunks'])==5 and gold[r['id']]['question']==r['question']
        for p in r['candidate_pages']:assert Path(p['path']).is_file(),p
        clean.append(dict(id=r['id'],question=r['question'],dataset=r['dataset'],candidate_pages=r['candidate_pages'],policy_chunks=r['visdom_chunks']))
    clean.sort(key=lambda r:hashlib.sha256(('scope322'+r['id']).encode()).hexdigest())
    write(HERE/'INPUTS.jsonl',clean)
    write(HERE/'DIAGNOSTIC.jsonl',[dict(question_id=r['id'],question=r['question'],dataset=r['dataset'],reference_answer=gold[r['id']]['reference_answer']) for r in clean])
    panel=[]
    for d in sorted({r['dataset'] for r in clean}):
        panel.extend(r['id'] for r in sorted([r for r in clean if r['dataset']==d],key=lambda r:hashlib.sha256(('scope-cost322'+r['id']).encode()).hexdigest())[:20])
    atomic(HERE/'COST_PANEL.json',dict(ids=panel,n=100,fixed_before_any_generation=True,selection='20 per dataset by fixed hash; outcomes never used',modes=['adaptive','joint','reference','fusion','fusion1000'],order='Fixed question hash shuffle, same across families; no outcome-dependent order',warm_service_only=True))
    fits={};configs={}
    for f in FAMILIES:
        old=ROOT/'experiments/b317_shared_adaptive_serving/frozen'/(f+'.json');c=json.loads(old.read_text())
        configs[f]=dict(original_config_sha256=sha(old),threshold=c['threshold'],feature=c['feature'])
        atomic(HERE/'frozen'/(f+'.json'),dict(c,name='SCOPE',formal_name='Source-Conditioned Optional Planning and Exit',execution_dependency='J parallel T; SEARCH only upon deferral',original_frozen_config=str(old),original_frozen_config_sha256=sha(old)))
        train=read(ROOT/'experiments/b309_all_expert_source_critic/data'/(f+'.jsonl'));qs={normalized(r['question']) for r in train}
        fits[f]=dict(training_contexts=len(train),normalized_question_string_matches=[r['id'] for r in clean if normalized(r['question']) in qs],note='Question-string matches alone are not source/example identity; no full-benchmark labels or records are fitted here.')
    code={str(p.relative_to(ROOT)):sha(p) for folder in ['b322_scope_fullbenchmark','b319_lazy_search_serving','b317_shared_adaptive_serving','b292_trained_source_critic','b276_unanchored_cached_choice','b277_cached_source_fusion','b138_state_aware_cascade','b139_shared_prefix_controller','b183_joint_cheap_control','b104_visdom_reader'] for p in (ROOT/'systems'/folder).glob('*.py')}
    atomic(HERE/'FROZEN.json',dict(unix=time.time(),name='SCOPE',formal_name='Source-Conditioned Optional Planning and Exit',questions=2271,datasets=dict(Counter(r['dataset'] for r in clean)),families=FAMILIES,arms=NAMES,inputs_sha256=sha(HERE/'INPUTS.jsonl'),source_manifest_sha256=sha(src),diagnostic_manifest_sha256=sha(diagnostic),policy_configs=configs,code_sha256=code,fit_question_audit=fits,controller_unchanged_from_verified_pilot=True,retrieval='Historical original-question BM25 top5 global textual chunks and the same frozen visual top5 pages for every matched actor. No gold-source filtering.',transfer_shift='Pilot trained/calibrated on visual-source-scoped text. Global benchmark text is a frozen deployment shift, not silently claimed identical.',decoding=dict(backend='native HF BF16 SDPA',greedy=True,thinking=False,pixel_cap=1003520),budgets=dict(visual_rag=256,text_rag=256,joint=512,text=512,search=160,locate=192,ground=320,solve=512,fusion_readers=512,fusion=512,fusion1000=1000),cost='Actual adaptive execution on all rows; paired reference and joint timing on fixed100 panel. Quality-only counterfactuals reuse identical actor outputs, not replayed latency.',history='This established benchmark has previously been inspected; call this frozen full-suite transfer, not a new untouched benchmark. No fitting, calibration, threshold or family selection uses its outcomes.',improvement_rule='Keep this reference immutable. Subsequent fitting/selection uses separate FIT/CAL only; new variants must disclose which results are exploratory.',no_online_teacher=True,reference_available_only_to_offline_grader=True))
    atomic(HERE/'STATE.json',dict(phase='prepared_frozen_full_suite',collect_jobs=[],grade_jobs=[],expanded_limit=20,counts={}))
    (HERE/'RESULTS.md').write_text('# SCOPE: full-benchmark evaluation\n\nStatus: prepared, no full-benchmark scores yet. Frozen controller; 2,271 questions per checkpoint for Qwen3-VL-2B, Qwen3.5-2B and Gemma4-E4B. See STATE.json for actual completion.\n')
    print(json.dumps(dict(questions=len(clean),datasets=dict(Counter(r['dataset'] for r in clean)),timing_panel=len(panel),configs=configs)))
if __name__=='__main__':prepare()
