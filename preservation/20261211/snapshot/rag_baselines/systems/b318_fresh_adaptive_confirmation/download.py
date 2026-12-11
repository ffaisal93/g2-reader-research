"""Source-only downloads and byte separation, no model outcomes."""
import hashlib,json,urllib.request,urllib.parse,concurrent.futures
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
def main():
    import systems.b156_native_source_clean_policy.download as download
    download.HERE=HERE;download.main()
    # The historical downloader writes this marker only after a network
    # download. A recovered final version can leave every item already cached.
    downloaded=read(HERE/'PDF_DOWNLOADS.jsonl')
    assert len(downloaded)==32
    for r in downloaded:
        p=HERE/'pdf'/(r['document_id']+'.pdf');assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    atomic(HERE/'CONFIRMATION_DOWNLOAD_READY.json',dict(documents=32,document_ids=sorted(r['document_id'] for r in downloaded),no_student_answers_on_confirmation=True,all_pdf_bytes_verified=True))
    old=set()
    for folder in ['b156_native_source_clean_policy','b197_fresh_native_reserve']:
        old.update(r['sha256'] for r in read(ROOT/'experiments'/folder/'PDF_DOWNLOADS.jsonl'))
    new=read(HERE/'PDF_DOWNLOADS.jsonl');assert len(new)==32 and not old&{r['sha256'] for r in new};assert len({r['sha256'] for r in new})==32
    atomic(HERE/'PDF_BYTE_SEPARATION.json',dict(papers=32,no_sha256_overlap_with_old_native_source_pools=True))
    chartroot=ROOT/'experiments/b270_human_chart_training';commit=json.loads((chartroot/'DOWNLOAD_METADATA.json').read_text())['commit'];blocked={hashlib.sha256(p.read_bytes()).hexdigest() for p in (chartroot/'images').glob('*.png')};rows=read(HERE/'charts/source_questions.jsonl')
    def one(r):
        p=HERE/'charts/images'/r['chart_id'];assert Path(r['chart_id']).name==r['chart_id']
        if not p.exists():
            url='https://raw.githubusercontent.com/vis-nlp/ChartQA/'+commit+'/'+urllib.parse.quote('ChartQA Dataset/train/png/'+r['chart_id'])
            with urllib.request.urlopen(url,timeout=60) as response:body=response.read()
            assert body.startswith(b'\x89PNG\r\n\x1a\n');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(body)
        sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha not in blocked,'Duplicate source bytes; withhold before any QA, do not silently replace'
        return dict(r,image=dict(path=str(p),sha256=sha,bytes=p.stat().st_size))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:charts=list(pool.map(one,rows))
    assert len({r['image']['sha256'] for r in charts})==16
    write(HERE/'charts/human_sources.jsonl',charts);atomic(HERE/'charts/BYTE_SEPARATION.json',dict(charts=16,blocked_known_chart_hashes=len(blocked),no_prior_chart_image_hash_overlap=True,commit=commit,no_gold_table_downloaded=True))
    import systems.b156_native_source_clean_policy.native as native
    native.HERE=HERE;native.prepare('confirmation')
if __name__=='__main__':main()
