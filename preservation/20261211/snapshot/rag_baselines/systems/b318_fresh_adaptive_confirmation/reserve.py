"""Outcome-blind source reserve for one frozen common-policy confirmation.

No student generation, controller fitting or outcome-based replacement here.
Native papers follow the earlier human-reference source protocol. Charts use
unused official human TRAIN images and remain a known-chart curriculum.
"""
import hashlib,json,time
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b156_native_source_clean_policy.reserve import qnorm,norm,OLD as PUBLIC,HERE as NATIVE
from systems.b270_human_chart_training.prepare import bucket
HERE=ROOT/'experiments/b318_fresh_adaptive_confirmation'
def digest(s):return hashlib.sha256(('318-outcome-blind-reserve-'+s).encode()).hexdigest()
def main():
    assert not (HERE/'RESERVATION.json').exists(),'Reserve already fixed; never silently resample'
    frozen=ROOT/'experiments/b317_shared_adaptive_serving/FROZEN.json';assert frozen.exists()
    import systems.b197_fresh_native_reserve.capacity as capacity
    capacity.HERE=HERE
    pools,blocked,questions=capacity.main()
    prior=json.loads((ROOT/'analysis/b293_prospective_source_capacity/AFTER_ALL_PRIOR_ACTUAL_SOURCES.json').read_text())
    source_files=[Path(p) for p in prior['additional_actual_source_files']]
    source_files += [ROOT/'experiments/b309_all_expert_source_critic/inputs'/(f+'.jsonl') for f in ['q3','q35','gemma4_e4b']]
    for path in source_files:
        for r in read(path):
            questions.add(qnorm(r.get('question','')))
            values=[r]+r.get('candidate_pages',[])+r.get('policy_chunks',[])+r.get('original_chunks',[])
            for v in values:
                d=str(v.get('document_id',v.get('document',''))).removeprefix('all::');d=norm(d)
                if d:blocked.add(d)
    used=set();selected=[];available={}
    # Question selection uses only a fixed hash after nonempty human reference
    # and source-format eligibility. It never uses any model answer or grade.
    for g in ['figure_or_table','prose']:
        candidates={d:[r for r in rr if qnorm(r['question']) not in questions] for d,rr in pools[g].items() if d not in blocked and d not in used};candidates={d:rr for d,rr in candidates.items() if rr};available[g]=dict(papers=len(candidates),questions=sum(map(len,candidates.values())));assert len(candidates)>=16
        docs=sorted(candidates,key=digest)[:16]
        for d in docs:
            row=min(candidates[d],key=lambda r:digest(d+'::'+r['source_question_key']));row=dict(row,id='fresh318_'+digest(d+'::'+row['source_question_key'])[:24],cascade_split='confirmation',source_group_id=d);selected.append(row);used.add(d)
    # Retain explicit public split provenance. Test references are confirmation
    # only, never supplied to weights, thresholds or online requests.
    qasper_split={}
    for label,path in [('train',PUBLIC/'native_qasper/qasper-train-v0.3.json'),('dev',PUBLIC/'native_qasper/qasper-dev-v0.3.json'),('test',NATIVE/'public_metadata/qasper-test-v0.3.json')]:
        for paper in json.loads(path.read_text()).values():
            for qa in paper['qas']:qasper_split[qa['question_id']]=label
    for r in selected:r['public_split']=qasper_split[r['source_question_key']] if r['dataset']=='qasper_native' else 'test'
    chartroot=ROOT/'experiments/b270_human_chart_training';chart_raw=json.loads((chartroot/'data/train_human.json').read_text());blocked_names={p.name for p in (chartroot/'images').glob('*')};blocked_names.add('two_col_5396.png');chart=[];chartused=set()
    for g in ['arithmetic','counting','comparison','lookup_or_other']:
        candidates=sorted([r for r in chart_raw if bucket(r['query'])==g and qnorm(r['query']) not in questions and r['imgname'] not in blocked_names],key=lambda r:digest(r['imgname']+'::'+r['query']));n=0
        for r in candidates:
            if r['imgname'] in chartused:continue
            chartused.add(r['imgname']);chart.append(dict(id='fresh318_chart_'+digest(r['imgname']+'::'+r['query'])[:24],chart_id=r['imgname'],question=r['query'],reference_answer=str(r['label']),sampling_bucket=g,public_split='train',reference_origin='official_human_train',cascade_split='confirmation'));n+=1
            if n==4:break
        assert n==4
    diagnostics=[dict(question_id=r['id'],question=r['question'],reference_answer=r['reference_answer'],stratum=r['stratum']) for r in selected]+[dict(question_id=r['id'],question=r['question'],reference_answer=r['reference_answer'],stratum='chart') for r in chart]
    native=[{k:v for k,v in r.items() if k!='reference_answer'} for r in selected];chartmeta=[{k:v for k,v in r.items() if k!='reference_answer'} for r in chart]
    write(HERE/'source_questions.jsonl',native);write(HERE/'splits/confirmation/source_questions.jsonl',native);write(HERE/'splits/confirmation/diagnostic.jsonl',diagnostics[:32]);write(HERE/'diagnostic.jsonl',diagnostics);write(HERE/'charts/source_questions.jsonl',chartmeta)
    atomic(HERE/'RESERVATION.json',dict(unix=time.time(),native_questions=32,native_unique_target_papers=32,native_strata={'figure_or_table':16,'prose':16},known_chart_questions=16,chart_unique_names=16,chart_sampling_buckets=4,available_before_reservation=available,blocked_native_document_ids=len(blocked),blocked_question_strings=len(questions),source_files=[str(p) for p in source_files],frozen_common_policy=str(frozen),frozen_policy_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),sampling='One fixed hash question per source, no student-answer or grade selection. Charts four per broad question-form bucket.',public_test_used_only_for_frozen_confirmation=True,all_student_outputs_unconsumed=True,not_full_visdom_benchmark=True,chart_is_known_region_curriculum=True,remaining_native_figure_papers=available['figure_or_table']['papers']-16,byte_duplicate_source_audit_required_before_generation=True,no_final_success_claim=True))
    print(json.dumps(dict(native=32,chart=16,available=available,no_student_generation=True)))
if __name__=='__main__':main()
