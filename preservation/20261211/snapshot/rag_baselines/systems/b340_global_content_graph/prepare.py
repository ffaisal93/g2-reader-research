"""Freeze a question-independent source inventory. No learned graph attributes reused."""
import json, shutil, time
from systems.b340_global_content_graph.common import *

def main():
    manifest=HERE/'MANIFEST.json'
    if manifest.exists():
        m=json.loads(manifest.read_text());assert sha(HERE/'SOURCES.json')==m['sources_sha256'];return
    docs=sorted(read(ORIGINAL/'DOCUMENTS.jsonl'),key=lambda r:(r['dataset'],r['document']))
    assert len(docs)==len({(r['dataset'],r['document']) for r in docs})==1277
    nodes=[];source_hashes={}
    for doc in docs:
        path=ORIGINAL/'graphs'/FAMILY/dstem(doc)
        value=json.loads(path.read_text());assert value['source_only'] and not value['query_or_reference_used']
        offset=len(nodes);raw=value['nodes'];text_count=sum(not n['visual'] for n in raw)
        for i,n in enumerate(raw):
            # Copy only source fields, never the old evolved descriptions, links or vectors.
            node=dict(index=len(nodes),dataset=doc['dataset'],document=doc['document'],local_index=i,
                content=n['content'],visual=n['visual'],source_context=n.get('text_content',''))
            if n['visual']:assert Path(n['content']).is_file(),n['content']
            # Full image caption/context are recovered from the original parser cache below.
            nodes.append(node)
        source_hashes[doc['dataset']+'::'+doc['document']]=sha(path)
    # Recover original raw image context + caption using the pinned source extractor.
    # This has no dependency on questions, old embeddings or old generated descriptions.
    from systems.b337_g2_qwen3vl32b.graph import parsed_directory
    from utils.mineru_utils import extract_chunk_from_mineru,extract_image_from_mineru
    def node_sources(doc):
        directory=parsed_directory(doc)
        texts=extract_chunk_from_mineru(str(directory))
        content=json.loads(next(directory.glob('*_content_list.json')).read_text())
        images=[]
        for idx,item in enumerate(content):
            if item.get('type') not in ['image','table'] or not item.get('img_path'):continue
            prefix='image' if item['type']=='image' else 'table'
            caption=' '.join((item.get(prefix+'_caption',[]) or [])+(item.get(prefix+'_footnote',[]) or [])).strip()
            words=[];count=0;j=idx-1
            while j>=0 and count<1000:
                add=content[j].get('text','').split()[-(1000-count):];words=add+words;count+=len(add);j-=1
            count=0;j=idx+1
            while j<len(content) and count<1000:
                add=content[j].get('text','').split()[:1000-count];words+=add;count+=len(add);j+=1
            images.append(dict(content=str((directory/item['img_path']).resolve()),visual=True,context=' '.join(words).strip(),caption=caption))
        return [dict(content=t,visual=False) for t in texts]+images
    cursor=0
    for doc in docs:
        raw=node_sources(doc)
        for i,n in enumerate(raw):
            target=nodes[cursor];assert target['document']==doc['document'] and target['local_index']==i
            assert target['content']==n['content'] and target['visual']==n['visual']
            target['source_context']=n.get('context','');target['caption']=n.get('caption','');cursor+=1
    assert cursor==len(nodes)
    for doc in docs:
        text=[n['index'] for n in nodes if n['dataset']==doc['dataset'] and n['document']==doc['document'] and not n['visual']]
        for p,i in enumerate(text):nodes[i]['initial_links']=[j for j in text[max(0,p-2):p+3] if j!=i]
    for n in nodes:n.setdefault('initial_links',[])
    atomic(HERE/'SOURCES.json',nodes);atomic(HERE/'DOCUMENTS.json',docs)
    # Online question inputs are kept separately from the offline graph source inventory.
    shutil.copyfile(ORIGINAL/'INPUTS.jsonl',HERE/'INPUTS.jsonl')
    rows=read(HERE/'INPUTS.jsonl');assert len(rows)==len({r['id'] for r in rows})==2271
    atomic(manifest,dict(model='Qwen3-VL-32B-Instruct',documents=1277,nodes=len(nodes),questions=2271,
        repetitions=1,graph_count=1,graph_initialization='fresh model calls; shared raw MinerU parses only',
        offline_inputs=['document source content','document identifiers','within-document ordering'],
        offline_question_or_reference_used=False,retrieval_scope='same per-question allowed_documents as B337/B334; both nodes and edges filtered',
        offline_scope='all 1277 documents, including cross-document evolution',
        online_generator_sees='permitted raw text and images, not evolved summaries',
        source_hashes=source_hashes,sources_sha256=sha(HERE/'SOURCES.json'),input_sha256=sha(HERE/'INPUTS.jsonl'),
        graph_iterations=3,evolution_schedule='synchronous immutable per-pass snapshot, distributed node updates',
        semantic_candidates=5,exclude_self_from_offline_neighbors=True,maximum_evolved_links=5,
        online_top_k=5,online_rounds=3,embedding='BGE-base-en-v1.5, same B337 encoder/query instruction',
        online_transport='same B337 adapted planner, context and generation limits',
        caveats=['Global offline summaries/embeddings may use documents outside a question pool.',
          'Distributed evolution uses synchronous snapshots rather than B337 asynchronous within-pass updates.',
          'B338 author-code reference also differs in planner, context and retrieval implementation; not a graph-only ablation.'],
        ingestion_time='fresh graph initialization, 3 evolution passes, embedding and merging; excludes reused raw PDF parsing and model startup',
        wait_for=None, supersedes_paused_author_code_run=True,unix=time.time()))
    atomic(HERE/'STATE.json',dict(phase='waiting_for_author_code_run',submissions=[],unix=time.time()))
    print(json.dumps(dict(documents=1277,nodes=len(nodes),questions=2271)))
if __name__=='__main__':main()
