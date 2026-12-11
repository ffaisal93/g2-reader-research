"""Pin upstream, source-only inputs and published MinerU parsing provenance."""
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/b333_g2_reader'
PREFIX = {'paper_tab':'papertab', 'feta_tab':'fetatab', 'scigraphqa':'scgqa/mineru_result', 'spiqa':'spiqa', 'slidevqa':'slide'}
REPO = 'LittleWhite1031/G2-Reader'


def main():
    rows = [json.loads(line) for line in (ROOT / 'experiments/b332_question_pool/INPUTS.jsonl').open()]
    documents = sorted({(r['dataset'],d) for r in rows for d in r['allowed_documents']})
    assert len(rows) == 2271
    commit = subprocess.check_output(['git','-C',str(ROOT/'vendor/G2_Reader'),'rev-parse','HEAD'],text=True).strip()
    with urllib.request.urlopen('https://huggingface.co/api/datasets/'+REPO,timeout=30) as response:
        revision = json.load(response)['sha']
    HERE.mkdir(parents=True,exist_ok=True)
    manifest = [dict(dataset=dataset,document=document,remote_prefix=PREFIX[dataset]+'/'+document) for dataset,document in documents]
    (HERE/'DOCUMENTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
    # Explicit field whitelist: no answers, target-document identity or gold evidence.
    (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps({k:r[k] for k in ['id','dataset','question','allowed_documents']})+'\n' for r in rows))
    audit = dict(upstream_commit=commit, parsed_dataset=REPO, parsed_revision=revision,
        documents=len(manifest), questions=len(rows), readers=['q3','q35','gemma4_e4b'],
        shared_embedding_model=str(ROOT.parent/'models/bge-base-en-v1.5'),
        parsed_content_only=True, reuse_published_reader_generated_graphs=False,
        status='source_ingestion_preparation; online implementation not yet validated',
        required_code_adjustments=[
            'Released construct_memory defaults to evolve_iters=1; paper says 3. Set explicitly.',
            'Released online retrieval uses semantic5 plus BM25 extras and fallback top10. Enforce declared top5 candidate budget and log totals.',
            'Released max_adjust_rounds=3 permits initial round plus three adjustments. Distinguish initial pass from refinements.',
            'Released config hardcodes external embedding/chat endpoints. Replace with local services and fixed reader-specific profiles.',
            'Released ingestion can build memories per question. Cache document-only graphs and enforce question-specific access without using answers.',
            'Keep native graph evolution and planning; do not silently substitute a rule-based Lite graph.'
        ])
    (HERE/'PREPARATION.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':main()
