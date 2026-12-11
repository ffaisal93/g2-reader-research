"""Publish measured results without altering historical main-table numbers."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
from systems.b328_compiled_source_policy.policy import HERE, ROOT, FAMILIES
from systems.b323_drvt_completion.run import atomic


def main():
    cost=json.loads((HERE/'target_cost/RESULTS.json').read_text())
    full=json.loads((HERE/'benchmark/RESULTS.json').read_text())
    paper=ROOT/'papers/draft_refine_acl_20261030'
    names=dict(q3='Qwen3-VL-2B',q35='Qwen3.5-2B',gemma4_e4b='Gemma4-E4B')
    lines=['### Full-benchmark actual paired cost: 20 fixed questions per model','',
        '| Model | SCOPE-C mean wall s | VisDoM mean wall s | SCOPE-C mean CUDA s | VisDoM mean CUDA s | CUDA work saved | Wall time saved |',
        '|---|---:|---:|---:|---:|---:|---:|']
    tex=[r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrrrrrrr}',r'\toprule',
        r'& \multicolumn{3}{c}{Full-suite Avg3} & \multicolumn{2}{c}{SCOPE-C} & \multicolumn{2}{c}{Savings vs fusion}\\',
        r'Checkpoint & Fusion & DR-V & DR-VT & Strict & Avg3 & CUDA & Wall\\',r'\midrule']
    for f in FAMILIES:
        m=cost['models'][f];q=full['models'][f]['quality'];c=m['mean_cost'];d=m['compiled_savings_vs']['fusion']
        assert m['all_same_eager_compiled_answers']
        numbers=[c['compiled']['wall_seconds'],c['fusion']['wall_seconds'],c['compiled']['gpu_seconds'],c['fusion']['gpu_seconds'],d['gpu_seconds']['percent_saved'],d['wall_seconds']['percent_saved']]
        lines.append('| '+names[f]+' | '+' | '.join(f'{x:.2f}' for x in numbers)+' |')
        numbers=[q['fusion']['avg3'],q['dr_visual']['avg3'],q['dr_visual_text']['avg3'],q['compiled']['percentages'][0],q['compiled']['avg3']]
        tex.append(names[f]+' & '+' & '.join(f'{x:.2f}' for x in numbers)+f" & {d['gpu_seconds']['percent_saved']:.2f}\\% & {d['wall_seconds']['percent_saved']:.2f}\\% "+r'\\')
    lines+=['', 'Every compared method is actually executed on the same input, host and two warmed replicas, with counterbalanced order. All attempted critic/cache/fallback work is charged. Per-input component warmup and cold loading are excluded. The cost cohort is a fixed20-question subset; full-suite quality has2,271 questions. These are not full-suite response-time measurements, energy, provisioned GPU-hours or throughput. Paired question and five-host bootstrap intervals, exact-answer parity and acquisition accounting are in the detailed cost report.', '',f'[Detailed measured cost report]({HERE}/target_cost/REPORT.md).','']
    text='\n'.join(lines)
    p=HERE/'RESULTS.md';s=p.read_text()
    pending='Full-benchmark paired cost panel: submitted; results pending. Do not combine fresh-panel costs with full-suite quality as an end-to-end benchmark cost measurement.'
    begin='<!-- TARGET MEASURED COST START -->';endcost='<!-- TARGET MEASURED COST END -->'
    block=begin+'\n\n'+text+'\n'+endcost
    if pending in s:s=s.replace(pending,block)
    else:
        assert s.count(begin)==s.count(endcost)==1
        s=s[:s.index(begin)]+block+s[s.index(endcost)+len(endcost):]
    p.write_text(s)
    main=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
    old=main.read_text();start='<!-- SCOPE COMPILED POLICY START -->';end='<!-- SCOPE COMPILED POLICY END -->'
    assert old.count(start)==old.count(end)==1
    main.write_text(old[:old.index(start)]+start+'\n\n'+s+'\n'+end+old[old.index(end)+len(end):])
    tex += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Frozen SCOPE-C transfer. Quality uses all 2,271 historical-suite questions per checkpoint; CUDA-work and wall-time savings use a separate actual same-host paired panel of 20 fixed questions per checkpoint (four per dataset). Fusion uses 512-token readers and a 1,000-token final fusion. All source-verification and attempted fallback work is included; cold loading and separately recorded warmup are excluded. CUDA intervals are not energy or provisioned node-hours. Qwen3 retains the original SCOPE policy; new Qwen3.5 and Gemma policies were selected only on FIT/CAL.}',
        r'\label{tab:scope-compiled-full}',r'\end{table*}']
    (paper/'tables/scope_compiled_full.tex').write_text('\n'.join(tex)+'\n')
    p=paper/'sections/compiled_policy.tex';s=p.read_text();marker='% The separate actual full-suite cost-panel table is inserted after collection.'
    assert marker in s or r'\input{tables/scope_compiled_full}' in s
    s=s.replace(marker,r'\input{tables/scope_compiled_full}'+'\n\n'+
        'The target-suite cost panel uses 20 fixed questions per checkpoint, four per dataset from the original outcome-independent timing panel. All eight algorithms run on the same host with per-input component warmup and counterbalanced measurement order. Two warmed replicas execute the actual calls, including every source check, cache operation, and attempted fallback. The records include warmup separately. Five host clusters limit hardware-uncertainty estimates; these are warm panel measurements, not energy, provisioned GPU-hours, or continuous-batch throughput. Paired intervals and byte-level output checks accompany the released results.\n')
    p.write_text(s)
    atomic(paper/'data/scope_compiled_results.json',dict(full_quality=full,target_cost=cost,fresh=json.loads((HERE/'fresh/RESULTS.json').read_text())))
    # Historical vLLM main rows must remain intact throughout the extension.
    historical={str(p.relative_to(paper)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [paper/'data/results.csv',paper/'tables/main_results.tex']}
    log=HERE/'logs/paper-compiled-build.log'
    with log.open('w') as stream:
        subprocess.run(['make','PYTHON=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python','pdf','zip'],cwd=paper,stdout=stream,stderr=subprocess.STDOUT,check=True)
    assert all(hashlib.sha256((paper/p).read_bytes()).hexdigest()==v for p,v in historical.items())
    textlog=log.read_text(errors='replace');assert 'Overfull' not in textlog and 'LaTeX Error' not in textlog
    audit=json.loads((paper/'BUILD_AUDIT.json').read_text())
    audit.update(last_compile_unix=time.time(),pdf_sha256=hashlib.sha256((paper/'build/main.pdf').read_bytes()).hexdigest(),
        portable_zip_sha256=hashlib.sha256((paper/'draft_refine_acl_overleaf.zip').read_bytes()).hexdigest(),
        latest_change='Separate frozen SCOPE-C policy learning, fresh transfer and actual target-panel cost; historical vLLM main-table rows unchanged.')
    atomic(paper/'BUILD_AUDIT.json',audit)
    atomic(HERE/'PUBLICATION_AUDIT.json',dict(unix=time.time(),historical_vllm_files_unchanged=historical,
        main_results_path=str(main),paper_compile_passed=True,portable_zip_rebuilt=True,actual_target_cost_complete=True))
    print(json.dumps(dict(main_report=str(main),paper_pdf=str(paper/'build/main.pdf'))))


if __name__=='__main__':main()
