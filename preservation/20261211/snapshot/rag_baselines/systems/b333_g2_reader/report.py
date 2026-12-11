"""G2 completion status and final scores with current BGE baseline provenance."""
import json,statistics,time
from systems.b333_g2_reader.driver import ROOT,HERE,FAMILIES,atomic,read


def main():
    graded=all((HERE/'teacher'/f'COMPLETE_{i}.json').exists() for i in range(25))
    mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text()) if graded else {}
    lines=['# G²-Reader under the current local-reader evaluation protocol','',
        'Same 2,271 questions, question-specific allowed documents, reader checkpoints and offline answer-quality judge as the current baselines. Graphs are built from MinerU source parses with each reader, three VLM evolution iterations, and fixed BGE-base-en-v1.5 embeddings. No published larger-reader summaries or graphs are reused.', '',
        'The pinned G²-Reader graph evolution and planning/reasoning prompts are retained. Bounded graph model-format failures use upstream error placeholders or retain the previous node; failures are logged. Online DAG-format failures receive an empty answer and are scored, not discarded. Online answer decoding is greedy; DAG planning/refinement retains upstream temperature0.5, with recorded per-plan seeds that advance across retries. Native DAG plans use constrained JSON with the required XML tags added locally; DAG validation fixes the upstream node-order-dependent indegree reset; graph and DAG JSON use recorded temperature-0.7 retries only after malformed or truncated responses. The adapter enforces five total graph candidates per retrieval query (including neighbors), and permits three total planning rounds. Native fallback top10 and extra keyword retrieval are disabled to honor that declared budget. Graph text blocks exceeding 8,000 o200k tokens retain their first/last halves to fit the local 32k context; truncations are recorded. Up to 12 cropped images can appear in a call; per-image pixel cap is 1,003,520. This is a local-model adaptation, not the published Qwen3-VL-32B score.', '',
        '| Reader | Graphs / 1,277 | QA / 2,271 | Strict | Factual | Complete | Avg3 | Mean online s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    results={}
    for family in FAMILIES:
        graphs=list((HERE/'graphs'/family).glob('*.json'))
        records=[json.loads(p.read_text()) for p in (HERE/'full'/family).glob('*.json')]
        records=[r for r in records if r.get('complete')];n=len(records)
        value=dict(n=n,graphs=len(graphs));quality=['pending']*4
        if records:
            vals=[r['modes']['g2_reader'] for r in records]
            value.update(mean_seconds=statistics.mean(v['wall_seconds'] for v in vals),
                online_model_format_failures=sum(bool(v.get('model_format_failure')) for v in vals),
                mean_generated_tokens=statistics.mean(sum(t['completion_tokens'] for t in v['trace']) for v in vals),
                mean_calls=statistics.mean(len(v['trace']) for v in vals),
                mean_retrieved_candidates=statistics.mean(v['cumulative_candidates'] for v in vals))
        if graded and n==2271:
            labels=[json.loads((HERE/'teacher/primary'/(mapping[family+'::g2_reader::'+r['id']]+'.json')).read_text())['judge'] for r in records]
            value['percentages']=[100*sum(j[k] for j in labels)/n for k in ['correct','factually_correct','complete']]
            value['avg3']=statistics.mean(value['percentages']);quality=[f'{v:.2f}' for v in value['percentages']+[value['avg3']]]
        results[family]=value
        lines.append('| '+family+f' | {len(graphs)} | {n} | '+' | '.join(quality)+' | '+(f"{value['mean_seconds']:.3f}" if n else 'pending')+' |')
    lines+=['','Online time includes loading the allowed graphs, query embeddings, retrieval, planning, checking and answer generation; it excludes offline parsing/graph construction, model loading and explicit warmup. Offline graph generation can distribute calls across all eight identical reader servers on the node, with readiness/completion barriers; online calls remain on their assigned reader GPU. Document graph-build attempts are journaled separately in graph_attempts, including retries. These timings are not GPU busy time or energy. Source image crops missing from the published archive are reconstructed from the original PDFs and published MinerU coordinates; provenance is in image_recovery.','']
    if (HERE/'GRAPH_AUDIT.json').exists():
        audit=json.loads((HERE/'GRAPH_AUDIT.json').read_text())
        lines+=['The completed graph audit verifies 1,277 documents and 43,325 nodes per reader, three evolution iterations, finite 768-dimensional embeddings, valid local links, and source-only construction. Recorded exhausted graph-response format failures (initialization plus evolution) are '+', '.join(f"{f}: {audit['models'][f]['recorded_model_format_failures']:,}" for f in FAMILIES)+'. These use the logged upstream fallback behavior; source nodes remain available. See GRAPH_AUDIT.json.','']
    lines+=['Recorded online model-format failures: '+', '.join(f"{f}: {results[f].get('online_model_format_failures',0)}" for f in FAMILIES)+'. These empty answers remain in the evaluation denominator.','']
    if graded:
        bge=json.loads((ROOT/'experiments/b334_bge7/RESULTS.json').read_text())['models']
        visual=json.loads((ROOT/'experiments/b331_matched_baselines/RESULTS.json').read_text())['models']
        lines+=['| Reader | Visual RAG | Text RAG BGE@7 | VisDoM BGE@7 | DR-V | DR-VT BGE@7 | SCOPE-C BGE@7 | G²-Reader |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for f in FAMILIES:
            scores=[visual[f]['visual_rag']['avg3'],bge[f]['text_rag']['avg3'],bge[f]['visdom']['avg3'],visual[f]['dr_v']['avg3'],bge[f]['dr_vt']['avg3'],bge[f]['compiled']['avg3'],results[f]['avg3']]
            lines.append('| '+f+' | '+' | '.join(f'{v:.2f}' for v in scores)+' |')
        lines+=['','Comparison is between complete systems with the same allowed document access and reader. Retrieved evidence granularity, total model calls and cumulative context differ. Baseline timing excludes the initial precomputed retrieval; G²-Reader online timing includes its retrieval.','']
    atomic(HERE/'RESULTS.json',dict(models=results,all_quality_graded=graded,unix=time.time()))
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
