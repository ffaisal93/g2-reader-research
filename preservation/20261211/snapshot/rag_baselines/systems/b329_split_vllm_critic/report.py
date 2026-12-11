"""Honest pilot status; changed answers require independent quality labels."""
import json
from systems.b329_split_vllm_critic.run import HERE,FAMILIES,atomic


def main():
    result={};text=['# Frozen SCOPE-C: split vLLM-generation / HF-critic pilot','',
        'The learned policy, critic weights, prompts, image cap and output caps are unchanged. This is a backend-port experiment, not retraining.',
        '','First four predetermined questions per model, all FeTaQA; too small and narrow to establish a population quality or speed claim. Qwen3.5 early visual-only branch is not covered.',
        'HTTP response durations are not CUDA busy time. Allocated two-GPU seconds = twice end-to-end wall time. Cold loading and explicit warmup excluded.',
        '', '| Model | Cases | Exact SCOPE-C answers | Same outer action | Same refinement decision | Native SCOPE-C s | Split SCOPE-C s | Native fusion s | vLLM fusion s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    changed=[]
    for family in FAMILIES:
        native={r['id']:r for p in (HERE/'native'/family).glob('*.json') if (r:=json.loads(p.read_text())).get('complete') or r.get('execution_finished')}
        split={r['id']:r for p in (HERE/'split'/family).glob('*.json') if (r:=json.loads(p.read_text())).get('complete') or r.get('execution_finished')}
        ids=sorted(q for q in native.keys()&split.keys() if native[q]['job']==split[q]['job'] and native[q]['host']==split[q]['host'])
        n=len(ids)
        if not n:continue
        modes=lambda rows,name:[rows[q]['modes'][name] for q in ids]
        a=modes(native,'compiled');b=modes(split,'compiled')
        equal=sum(x['answer']==y['answer'] for x,y in zip(a,b));actions=sum(x['action']==y['action'] for x,y in zip(a,b))
        def expanded(v):return any(t['stage']=='ground' for t in v['trace'])
        expansion=sum(expanded(x)==expanded(y) for x,y in zip(a,b))
        seconds={backend+'_'+mode:sum(r['wall_seconds'] for r in modes(rows,mode))/n for backend,rows in [('native',native),('split',split)] for mode in ['compiled','fusion']}
        hf_work=dict(source_prefill_mean_wall_seconds=sum(sum(t.get('critic_source_prefill',{}).get('wall_seconds',0.) for t in v['trace']) for v in b)/n,
            critic_forward_mean_summed_wall_seconds=sum(sum(t.get('wall_seconds',0.) for t in v['trace'] if t['stage'].startswith('critic_')) for v in b)/n,
            source_prefill_overlaps_generator=True,not_additive_to_end_to_end_wall=True)
        tokens={backend+'_'+mode:sum(sum(t.get('output_tokens',0) for t in r['trace']) for r in modes(rows,mode))/n
            for backend,rows in [('native',native),('split',split)] for mode in ['compiled','fusion']}
        prompt_lengths=[]
        for q in ids:
            for mode in ['compiled','fusion']:
                ns={t['stage']:t for t in native[q]['modes'][mode]['trace']};ss={t['stage']:t for t in split[q]['modes'][mode]['trace']}
                for stage in ns.keys()&ss.keys()&{'joint','text','fusion_visual','fusion_text','visual_expert'}:
                    prompt_lengths.append(dict(id=q,mode=mode,stage=stage,native=ns[stage]['input_tokens'],split=ss[stage]['input_tokens'],
                        delta=ss[stage]['input_tokens']-ns[stage]['input_tokens']))
        result[family]=dict(n=n,exact_answers=equal,same_outer_action=actions,same_refinement=expansion,mean_wall_seconds=seconds,
            quality_preserved_by_answer_identity_only=equal==n,independent_quality_audit_required=equal!=n,
            split_repeatability_checks={q:split[q]['checks'] for q in ids},native_critic_work=hf_work,
            mean_generated_role_tokens=tokens,latency_change_not_a_same_token_kernel_speedup=True,
            constant_input_role_prompt_lengths=prompt_lengths)
        for q,x,y in zip(ids,a,b):
            if x['answer']!=y['answer']:changed.append(dict(id=q,family=family,native=x['answer'],split=y['answer']))
        text.append('| '+family+' | '+str(n)+' | '+str(equal)+' | '+str(actions)+' | '+str(expansion)+' | '+' | '.join(f'{seconds[k]:.3f}' for k in ['native_compiled','split_compiled','native_fusion','split_fusion'])+' |')
    text.extend(['','## Decode work and separate critic overhead','',
        'The same prompts/caps do not guarantee identical intermediate generations across backends. These are end-to-end deployment timings, not pure same-token kernel speedups.',
        '', '| Model | Native SCOPE-C tokens | Split SCOPE-C tokens | Native fusion tokens | vLLM fusion tokens | HF source prefill s | Critic checks s |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for family,r in result.items():
        t=r['mean_generated_role_tokens'];h=r['native_critic_work']
        text.append('| '+family+' | '+' | '.join(f'{t[k]:.2f}' for k in ['native_compiled','split_compiled','native_fusion','split_fusion'])+
            f" | {h['source_prefill_mean_wall_seconds']:.3f} | {h['critic_forward_mean_summed_wall_seconds']:.3f} |")
    text.extend(['','The one discarded HF prefill token per SCOPE execution is additionally charged in latency. Source-prefill time overlaps generation; these component durations must not be added to the end-to-end column.'])
    text.extend(['','## Input-format audit','',
        'Role text and external image bytes/caps are fixed, but backend rendering must also be audited. The constant-input role token-length deltas below are split minus native; equal lengths do not prove token-ID equality.'])
    for family,r in result.items():
        deltas=sorted({v['delta'] for v in r['constant_input_role_prompt_lengths']})
        text.append(f'- {family}: observed initial-role token-count deltas {deltas}.')
    text.extend(['','Gemma has one extra reported input token in its vLLM rendering. Its smoke-test quality/cost results are preliminary; exact prompt-token alignment should be resolved before claiming an identical-token backend comparison.'])
    quality={};repeatability_quality=[]
    if (HERE/'teacher/COMPLETE.json').exists():
        mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text());keys=['correct','factually_correct','complete']
        text.extend(['','## Offline anonymous quality check','',
            '| Model | Backend | Method | Strict | Factual | Complete | Avg3 |','|---|---|---|---:|---:|---:|---:|'])
        for family in FAMILIES:
            quality[family]={}
            for backend in ['native','split']:
                for mode in ['compiled','fusion']:
                    uids=[v for k,v in mapping.items() if k.startswith(backend+'::'+family+'::'+mode+'::')]
                    grades=[json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text())['judge'] for uid in uids]
                    metrics={k:100*sum(g[k] for g in grades)/len(grades) for k in keys}
                    metrics['avg3']=sum(metrics.values())/3;quality[family][backend+'_'+mode]=metrics
                    text.append('| '+family+' | '+backend+' | '+mode+' | '+' | '.join(f'{metrics[k]:.2f}' for k in keys+['avg3'])+' |')
        for name,uid in mapping.items():
            if name.startswith(('native_warm::','split_warm::')):
                measured_uid=mapping[name.replace('_warm::','::',1)]
                load=lambda u:json.loads((HERE/'teacher/primary'/(u+'.json')).read_text())['judge']
                warm,actual=load(uid),load(measured_uid)
                repeatability_quality.append(dict(candidate=name,warm={k:warm[k] for k in keys},measured={k:actual[k] for k in keys}))
        text.extend(['','## Generated-text repeatability','',
            'Warmup/measurement string differences are disclosed diagnostics, not silently counted as errors or discarded. All differing warm answers are also graded anonymously.',
            '',f'Differing warm answers graded: {len(repeatability_quality)}. See RESULTS.json for all per-candidate flags.'])
    atomic(HERE/'RESULTS.json',dict(families=result,quality=quality,changed_answers=changed,repeatability_quality=repeatability_quality,no_quality_retention_claim_without_grading=True))
    footer=('All measured and differing warm answers have valid anonymous quality labels. These small-panel results do not establish full-benchmark quality retention or serving throughput.'
        if quality else 'Changed answers must be judged before making a retained-quality claim.')
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n\n'+footer+' No aggregate historical result table has been overwritten.\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
