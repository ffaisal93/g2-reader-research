"""Dense page-level supervision from the existing source-clean LOCATE traces."""
import json,hashlib,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');SOURCE=ROOT/'experiments/b156_native_source_clean_policy';BANK=ROOT/'experiments/b194_joint_reuse_value';HERE=ROOT/'experiments/b206_page_relevance_encoder'
def read(p):
    with p.open() as f:return [json.loads(s) for s in f if s.strip()]
def main():
    audit={}
    for split in ['fit','calibration']:
        source={r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')};manifest={r['document']:r for r in read(SOURCE/'splits'/split/'pdf_manifest.jsonl')};cache={};out=[]
        for family in ['q3','q35']:
            counts=[0,0]
            for p in sorted((BANK/'states'/split/family).glob('*.json')):
                t=json.loads(p.read_text());row=source[t['id']];ranking=json.loads((SOURCE/'splits'/split/'retrieval/records'/(t['id']+'.json')).read_text())['retrieval'];inputs=[];target=[]
                for i,page in enumerate(row['candidate_pages']):
                    d=page['document_id']
                    if d not in cache:cache[d]=json.loads((SOURCE/'extraction'/d/(manifest[d]['pdf_sha256']+'.json')).read_text())['pages']
                    text=cache[d][page['page_index']]
                    if len(text)>6000:text=text[:3000]+'\n[...]\n'+text[-3000:]
                    mean=sum(v['score'] for v in ranking)/5;score=ranking[i]['score']/max(abs(mean),1e-9)
                    prompt='Reader family: '+family+'\nQuestion: '+row['question'][:1500]+'\nRetrieved candidate rank: '+str(i+1)+' of5; normalized retrieval score: '+format(score,'.3f')+'\nCandidate page text:\n'+text
                    label=int(page['id'] in t['selected_pages']);inputs.append(prompt);target.append(label);counts[label]+=1
                if split=='fit':out.extend(dict(id=t['id']+'::'+family+'::'+str(i),question_id=t['id'],family=family,source_group_id=t['source_group_id'],text=text,label=label) for i,(text,label) in enumerate(zip(inputs,target)))
                else:out.append(dict(id=t['id'],family=family,inputs=inputs,target=target,truth_mask=sum(v<<i for i,v in enumerate(target))))
            audit[split+'::'+family]=dict(questions=512 if split=='fit' else 128,page_class_counts=counts)
        path=HERE/'data'/(split+'.jsonl');path.write_text(''.join(json.dumps(v)+'\n' for v in out));audit[split+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE/'DATA_AUDIT.json').write_text(json.dumps(dict(created_unix=time.time(),splits=audit,teacher='Frozen public reader SEARCH+LOCATE selected pages',gold_reference_loaded=False,confirmation_loaded=False,raw_document_identifiers_in_model_input=False,page_text_is_existing_offline_extraction=True),indent=2)+'\n');print(json.dumps(audit))
if __name__=='__main__':main()
