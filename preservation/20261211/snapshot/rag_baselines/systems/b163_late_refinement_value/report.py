"""Native early-policy quality, cancellation cost, and cheap-control comparison."""
import argparse,hashlib,json
import numpy as np
from systems.b159_native_refinement_value.collect import SOURCE,ROOT
from systems.b163_late_refinement_value.train import HERE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b144_primary_aligned_controller.report import reduction_interval

FAMILIES=['q3','q35','gemma4_e4b'];MODES=['always_reference','adaptive','prefix_only','text_prefix_only','direct_512','text_512','aligned_text_512','fusion_control']
KEYS=['correct','factually_correct','complete']

def prepare(split):
    folder=SOURCE/'splits'/split;rows=read(folder/'generation.jsonl')
    if split=='confirmation':
        frozen=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text())
        for path,digest in frozen['native_data_sha256'].items():
            assert hashlib.sha256(__import__('pathlib').Path(path).read_bytes()).hexdigest()==digest,('Changed frozen evaluation data',path)
    refs={r['question_id']:r for r in read(folder/'diagnostic.jsonl')}
    base=HERE/('calibration_serving' if split=='calibration' else 'confirmation')
    requests={}
    for family in FAMILIES:
        for r in rows:
            value=json.loads((base/'timing'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())
            assert value['id']==r['id']
            for mode in MODES:
                text=value[mode]['answer'];uid=key(r['id'],text)
                requests[uid]=dict(question_id=uid,question=r['question'],reference_answer=refs[r['id']]['reference_answer'],dataset=r['dataset'])
                atomic(base/'canonical/records'/(uid+'.json'),dict(id=uid,answer=text.strip()))
                dest=base/'canonical/judgments'/('anonymous__'+uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
                # Reuse only an exact question+answer primary judgment. Support
                # checks never substitute for answer correctness grades.
                prior=SOURCE/'teacher/primary'/(uid+'.json')
                if not prior.exists():prior=ROOT/'experiments/b158_native_continuation_value/teacher/primary'/(uid+'.json')
                if prior.exists() and not dest.exists():dest.symlink_to(prior)
    write(base/'canonical/diagnostic.jsonl',[requests[k] for k in sorted(requests)])
    missing=[k for k in requests if not (base/'canonical/judgments'/('anonymous__'+k+'.json')).exists()]
    atomic(base/'canonical/MANIFEST.json',dict(questions=len(rows),requests=len(requests),missing=missing,
        anonymous_exact_question_answer_deduplication=True,policy_selection_uses_these_labels=split=='calibration'))
    from systems.b163_late_refinement_value import paired
    paired.configure(split);paired.prepare()

def report(split):
    folder=SOURCE/'splits'/split;rows=read(folder/'generation.jsonl');groups=[r['source_group_id'] for r in rows]
    base=HERE/('calibration_serving' if split=='calibration' else 'confirmation')
    from systems.b163_late_refinement_value import paired
    paired.configure(split);paired.report()
    sensitivity=json.loads((base/'paired/RESULTS.json').read_text())['models'];out={}
    lines=['# Refinement-value early policy: '+split,'',
        '| Model | Method | Strict correctness | Factual correctness | Completeness | Average | GPU-service seconds | Response seconds |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for family in FAMILIES:
        records=[json.loads((base/'timing'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows]
        scores={};methods={}
        for mode in MODES:
            values=[]
            for r,v in zip(rows,records):
                text=v[mode]['answer'];j=json.loads((base/'canonical/judgments'/('anonymous__'+key(r['id'],text)+'.json')).read_text())['judge']
                values.append([int(j[k]) if text.strip() else 0 for k in KEYS])
            scores[mode]=np.array(values);m=100*scores[mode].mean(0)
            methods[mode]=dict(strict=float(m[0]),factual=float(m[1]),complete=float(m[2]),average=float(m.mean()),
                gpu_seconds=float(np.mean([v[mode]['gpu_seconds'] for v in records])),
                response_seconds=float(np.mean([v[mode]['response_seconds'] for v in records])),
                policy_forwards=float(np.mean([v[mode].get('policy_forwards',0) for v in records])))
            t=methods[mode]
            lines.append('| {} | {} | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f}% | {:.3f} | {:.3f} |'.format(family,mode,t['strict'],t['factual'],t['complete'],t['average'],t['gpu_seconds'],t['response_seconds']))
        delta=scores['adaptive']-scores['always_reference']
        gpu=reduction_interval([v['always_reference']['gpu_seconds'] for v in records],[v['adaptive']['gpu_seconds'] for v in records],groups)
        latency=reduction_interval([v['always_reference']['response_seconds'] for v in records],[v['adaptive']['response_seconds'] for v in records],groups)
        saving=100*(1-methods['adaptive']['gpu_seconds']/methods['always_reference']['gpu_seconds'])
        speed=100*(1-methods['adaptive']['response_seconds']/methods['always_reference']['response_seconds'])
        parity=all(v.get('rejected_full_answer_bitwise_parity',True) for v in records)
        candidate_parity=all(v['completed_candidate_identity_parity'] for v in records)
        prefix_parity=all(v.get('prefix_matches_offline_calibration',True) for v in records)
        policy_parity=all(v.get('timing_protocol','').startswith('All methods warmed') and all(v.get('warmup_answer_identity_parity',{}).values()) and v.get('calibration_policy_action_parity',True) and v.get('policy_feature_input_parity',False) and v.get('late_policy_action_and_feature_parity',False) for v in records)
        quality=bool((100*delta.mean(0)>=-1).all());cost=bool(saving>=5 and gpu[0]>0);lat=bool(speed>0 and latency[0]>0)
        dominates=[]
        for mode in ['prefix_only','text_prefix_only','direct_512','text_512','aligned_text_512','fusion_control']:
            dominates.append(dict(mode=mode,dominates=bool((scores[mode].mean(0)>=scores['adaptive'].mean(0)).all() and
                methods[mode]['gpu_seconds']<=methods['adaptive']['gpu_seconds'] and
                methods[mode]['response_seconds']<=methods['adaptive']['response_seconds'])))
        paired_ok=sensitivity[family]['point_quality_within_1pp']
        has_exits=any(v['adaptive']['exit_stage'].startswith(('early_','late_')) for v in records)
        passed=bool(has_exits and quality and cost and lat and parity and candidate_parity and prefix_parity and policy_parity and paired_ok and not any(v['dominates'] for v in dominates))
        out[family]=dict(n=len(rows),source_documents=len(set(groups)),methods=methods,
            delta_strict_factual_complete_pp=(100*delta.mean(0)).tolist(),metric_gains=(delta>0).sum(0).tolist(),metric_harms=(delta<0).sum(0).tolist(),
            gpu_saving_percent=saving,gpu_saving_cluster95CI_percent=gpu,
            response_saving_percent=speed,response_saving_cluster95CI_percent=latency,
            early_exits=sum(v['adaptive']['exit_stage'].startswith(('early_','late_')) for v in records),
            exits_by_root={root:sum(v['adaptive'].get('selected_root')==root for v in records) for root in ['direct','visual','text']},
            rejected_answer_bitwise_parity=parity,completed_candidate_identity_parity=candidate_parity,
            offline_prefix_parity=prefix_parity if split=='calibration' else None,
            calibration_policy_action_parity=policy_parity if split=='calibration' else None,
            primary_quality_target_met=quality,gpu_target_met=cost,latency_target_met=lat,
            paired_sensitivity_passed=paired_ok,cheap_control_dominance=dominates,pilot_point_targets_met=passed,
            population_noninferiority_proven=False)
    success=all(v['pilot_point_targets_met'] for v in out.values())
    atomic(base/'RESULTS.json',dict(models=out,all_model_point_targets_met=success,
        success_demonstrated=success and split=='confirmation',scope=split+' on independent native scientific-document sources',
        cancellation_and_rejected_decisions_charged=True,source_aligned_retrieval_in_latency=True,
        common_upstream_visual_retrieval_and_ingestion_excluded=True,
        timing_protocol='Every method receives an excluded query-shape warmup; timed reference/adaptive precedence is exactly balanced; method order otherwise independently shuffled. Warmup interval totals are retained.',
        cold_start_cost_or_allocated_billing_claimed=False,
        cost_definition='Steady-state generation/classification GPU intervals and returned response latency with two resident replicas; not allocated billing, energy, FLOPs or shared-pool throughput.',
        no_online_teacher=True,primary_grades_unchanged_by_paired_check=True,
        limitation='Pilot point targets and clustered cost intervals do not prove population quality noninferiority.'))
    lines+=['','All three quality metrics must individually remain within 1pp of the full reference; GPU savings >=5% with positive lower95%CI and latency savings with positive lower95%CI. All canceled work and classifier costs are counted. Blinded paired sensitivity and cheap controls must also pass.']
    (base/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(split=split,all_model_point_targets_met=success,models=out),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','report']);p.add_argument('--split',required=True,choices=['calibration']);a=p.parse_args()
    if a.phase=='prepare':prepare(a.split)
    else:report(a.split)
