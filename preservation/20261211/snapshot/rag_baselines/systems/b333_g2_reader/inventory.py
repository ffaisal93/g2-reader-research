"""CPU-only source validation, missing crop recovery, and balanced graph shards."""
import json
from concurrent.futures import ThreadPoolExecutor
from systems.b333_g2_reader.bootstrap import HERE
from systems.b333_g2_reader.graph import parsed_directory
from systems.b333_g2_reader.repair_images import repair_document
from utils.mineru_utils import extract_chunk_from_mineru


def one(row):
    recovered=repair_document(row)
    directory=parsed_directory(row)
    content=json.loads(next(directory.glob('*_content_list.json')).read_text())
    images=[e for e in content if e.get('type') in ['image','table'] and e.get('img_path')]
    assert all((directory/e['img_path']).is_file() for e in images),row
    text_count=len(extract_chunk_from_mineru(str(directory)))
    result={**row,'text_nodes':text_count,'image_nodes':len(images),'node_count':text_count+len(images),'recovered_images_this_pass':recovered}
    assert result['node_count']>0,row
    print(json.dumps(dict(inventory_document=row['document'],nodes=result['node_count'],recovered_images=recovered)),flush=True)
    return result


def main():
    rows=[json.loads(l) for l in (HERE/'DOCUMENTS.jsonl').open()]
    with ThreadPoolExecutor(max_workers=4) as pool:values=list(pool.map(one,rows))
    (HERE/'DOCUMENT_INVENTORY.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in values))
    bins=[[] for _ in range(384)];loads=[0]*384
    for row in sorted(values,key=lambda r:(-r['node_count'],r['dataset'],r['document'])):
        k=min(range(384),key=lambda i:(loads[i],i));bins[k].append(row);loads[k]+=row['node_count']
    (HERE/'GRAPH_SHARDS.json').write_text(json.dumps(bins)+'\n')
    (HERE/'INVENTORY_COMPLETE.json').write_text(json.dumps(dict(documents=len(values),nodes=sum(r['node_count'] for r in values),shards=384,shard_node_loads=loads,all_images_present=True))+'\n')


if __name__=='__main__':main()
