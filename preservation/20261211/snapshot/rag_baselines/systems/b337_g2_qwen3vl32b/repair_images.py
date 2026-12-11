"""Recover omitted published figure files from the same PDFs and MinerU bboxes."""
import hashlib,json,subprocess,tempfile,fcntl
from pathlib import Path
from PIL import Image
from systems.b337_g2_qwen3vl32b.bootstrap import ROOT,HERE
PDF_DIR={'scigraphqa':'scigraphvqa','feta_tab':'feta_tab','paper_tab':'paper_tab','spiqa':'spiqa','slidevqa':'slidevqa'}


def _repair_document(row):
    manifest=json.loads((HERE/'parsed_manifests'/row['dataset']/(row['document']+'.json')).read_text())
    listing=next(HERE/'parsed'/v['path'] for v in manifest['files'] if v['path'].endswith('_content_list.json'))
    elements=json.loads(listing.read_text());missing=[e for e in elements if e.get('img_path') and not (listing.parent/e['img_path']).exists()]
    if not missing:return 0
    pdf=ROOT/'benchmarks/VisDoM_official'/PDF_DIR[row['dataset']]/'docs'/(row['document']+'.pdf')
    assert pdf.exists(),pdf
    log=[]
    with tempfile.TemporaryDirectory(prefix='g2_crops_',dir=str(HERE/'image_recovery_tmp')) as temporary:
        for page in sorted({e['page_idx'] for e in missing}):
            prefix=Path(temporary)/('page_'+str(page))
            subprocess.run(['pdftoppm','-f',str(page+1),'-l',str(page+1),'-singlefile','-scale-to','1800','-png',str(pdf),str(prefix)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=120)
            im=Image.open(prefix.with_suffix('.png')).convert('RGB')
            for item in [e for e in missing if e['page_idx']==page]:
                x0,y0,x1,y1=item['bbox'];assert 0<=x0<x1<=1000 and 0<=y0<y1<=1000,item['bbox']
                bounds=(int(x0*im.width/1000),int(y0*im.height/1000),int(x1*im.width/1000),int(y1*im.height/1000))
                out=listing.parent/item['img_path'];out.parent.mkdir(parents=True,exist_ok=True)
                im.crop(bounds).save(out,format='JPEG',quality=95)
                log.append(dict(path=str(out),pdf=str(pdf),page_idx=page,mineru_bbox=item['bbox'],normalized_bbox_scale=1000,sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    dest=HERE/'image_recovery'/row['dataset']/(row['document']+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(dict(dataset=row['dataset'],document=row['document'],recovered=log),indent=2)+'\n')
    return len(log)


def repair_document(row):
    (HERE/'image_recovery_tmp').mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256((row['dataset']+'::'+row['document']).encode()).hexdigest()
    with (HERE/'image_recovery_tmp'/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _repair_document(row)
