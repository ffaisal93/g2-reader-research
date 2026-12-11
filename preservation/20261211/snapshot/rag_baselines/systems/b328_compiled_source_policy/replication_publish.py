"""Publish the fixed independent cost replication regardless of its sign."""
import hashlib
import json
import subprocess
import time
from systems.b328_compiled_source_policy.cost_replication import HERE, POLICY, ROOT, atomic


def main():
    r=json.loads((HERE/'RESULTS.json').read_text());assert r['n']==80 and r['not_pooled']
    c=r['comparisons'];supported=r['work_savings_supported_by_both_cluster_intervals']
    lines=['### Gemma independent fixed80 cost replication','',
        '| Model | n | VisDoM mean CUDA s | SCOPE-C mean CUDA s | CUDA work saved | Wall time saved |',
        '|---|---:|---:|---:|---:|---:|',
        f"| Gemma4-E4B | 80 | {r['mean_cost']['fusion']['gpu_seconds']:.2f} | {r['mean_cost']['compiled']['gpu_seconds']:.2f} | {c['gpu_seconds']['host_bootstrap']['saving_percent']:.2f}% | {c['wall_seconds']['host_bootstrap']['saving_percent']:.2f}% |",'',
        'This is a single fixed replication on all80 remaining original cost-panel questions. The initial20 are not pooled into its interval, and no question is selected or excluded using quality, policy actions or measured cost. QA prompts, weights and policy remain frozen. All80 actual compiled/fusion outputs reproduce the full-suite quality answers byte for byte.', '',
        'GPU-work savings supported by both host and actual-source-component intervals: **'+str(supported)+'**. Exact intervals: '+json.dumps(c['gpu_seconds'])+'.','',
        f"These are average savings: {r['descriptive_request_distributions']['wall_seconds']['requests_where_compiled_uses_more']}/80 adaptive requests are slower. Observed p95 wall time is {r['descriptive_request_distributions']['wall_seconds']['methods']['compiled']['p95']:.2f}s versus {r['descriptive_request_distributions']['wall_seconds']['methods']['fusion']['p95']:.2f}s for fusion. The optional expensive branch increases tail latency.",'',
        f'[Independent replication report]({HERE}/REPORT.md).','']
    text='\n'.join(lines);p=POLICY/'RESULTS.md';s=p.read_text();begin='<!-- GEMMA COST REPLICATION START -->';end='<!-- GEMMA COST REPLICATION END -->';block=begin+'\n\n'+text+'\n'+end
    if begin in s:s=s[:s.index(begin)]+block+s[s.index(end)+len(end):]
    else:s+='\n'+block+'\n'
    s=s.replace('A single independent replication on all80 remaining questions of the original fixed100 cost panel is running with the policy unchanged; these80 are not pooled into the confirmatory interval.', 'The completed fixed80 independent replication is reported below; it does not pool the initial20.')
    p.write_text(s)
    main=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md';v=main.read_text();a='<!-- SCOPE COMPILED POLICY START -->';b='<!-- SCOPE COMPILED POLICY END -->';assert v.count(a)==v.count(b)==1;main.write_text(v[:v.index(a)]+a+'\n\n'+s+'\n'+b+v[v.index(b)+len(b):])
    paper=ROOT/'papers/draft_refine_acl_20261030';p=paper/'sections/compiled_policy.tex';s=p.read_text();marker='% GEMMA COST REPLICATION'
    paragraph=(marker+'\n\\paragraph{Independent cost replication.}\n'
        'The initial 20-question Gemma cost panel has positive mean work saving but an interval containing zero. We therefore freeze a single independent replication on all 80 remaining questions of the original outcome-independent 100-question panel. The policy is unchanged; the initial 20 are not pooled into this interval. Both algorithms execute again on two warmed replicas, with counterbalanced order and all attempted verification and fallback work charged. Every output reproduces its frozen full-suite quality answer byte for byte. '
        f"Mean CUDA-work saving is {c['gpu_seconds']['host_bootstrap']['saving_percent']:.2f}\\%, with a host-clustered 95\\% interval of [{c['gpu_seconds']['host_bootstrap']['ci95_percent'][0]:.2f}, {c['gpu_seconds']['host_bootstrap']['ci95_percent'][1]:.2f}]\\%. ")
    source=c['gpu_seconds']['source_component_bootstrap'];ci=source['ci95_percent']
    if ci is not None:paragraph+=f"The actual-source-component interval is [{ci[0]:.2f}, {ci[1]:.2f}]\\% across {source['clusters']} components. "
    paragraph+=('Both clustered intervals support positive GPU-work saving. ' if supported else 'The clustered intervals do not jointly establish positive GPU-work saving. ')
    dist=r['descriptive_request_distributions']['wall_seconds']
    paragraph+=f"These are average savings: {dist['requests_where_compiled_uses_more']}/80 adaptive requests are slower; observed response-time p95 is {dist['methods']['compiled']['p95']:.2f}s versus fusion's {dist['methods']['fusion']['p95']:.2f}s. "
    paragraph+='Cold loading and separately recorded warmup are excluded; these intervals concern warm CUDA work, not energy or provisioned node-hours.\n'
    if marker in s:s=s[:s.index(marker)]+paragraph
    else:s+='\n'+paragraph
    p.write_text(s)
    atomic(paper/'data/scope_compiled_cost_replication.json',r)
    previous=json.loads((POLICY/'PUBLICATION_AUDIT.json').read_text())['historical_vllm_files_unchanged']
    with (POLICY/'logs/paper-replication-build.log').open('w') as stream:
        subprocess.run(['make','PYTHON=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python','pdf','zip'],cwd=paper,stdout=stream,stderr=subprocess.STDOUT,check=True)
    assert all(hashlib.sha256((paper/p).read_bytes()).hexdigest()==v for p,v in previous.items())
    log=(POLICY/'logs/paper-replication-build.log').read_text(errors='replace');assert 'Overfull' not in log and 'LaTeX Error' not in log
    audit=json.loads((paper/'BUILD_AUDIT.json').read_text());audit.update(last_compile_unix=time.time(),pdf_sha256=hashlib.sha256((paper/'build/main.pdf').read_bytes()).hexdigest(),portable_zip_sha256=hashlib.sha256((paper/'draft_refine_acl_overleaf.zip').read_bytes()).hexdigest(),latest_change='Added fixed independent80 Gemma cost replication, including clustered uncertainty; historical vLLM main rows unchanged.')
    atomic(paper/'BUILD_AUDIT.json',audit)
    quality=json.loads((POLICY/'benchmark/RESULTS.json').read_text())
    mean_win=all(m['quality']['compiled']['avg3']>m['quality']['fusion']['avg3'] for m in quality['models'].values())
    atomic(POLICY/'EVIDENCE_STATUS.json',dict(unix=time.time(),full_suite_avg3_above_visdom_all3=mean_win,gemma_fixed_independent_work_replication_supported=supported,
        not_dominance_on_every_quality_metric=True,qwen35_strict_below_DR_V=True,qwen3_policy_unchanged_from_scope=True,
        no_online_teacher=True,no_test_feedback_to_policy_fitting=True,historical_suite_not_untouched=True,
        source_held_quality_sample_small=True,no_population_noninferiority_or_energy_or_throughput_claim=True))
    print(json.dumps(dict(full_avg3_win_all3=mean_win,independent_gemma_work_supported=supported,paper_compile_passed=True)))


if __name__=='__main__':main()
