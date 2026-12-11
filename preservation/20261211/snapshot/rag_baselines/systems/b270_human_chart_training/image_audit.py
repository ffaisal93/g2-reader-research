"""Pixel-duplicate screen; explicitly not proof of semantic source identity."""
import concurrent.futures, hashlib, io, json
from pathlib import Path
from PIL import Image
from systems.b270_human_chart_training.prepare import HERE
from systems.b156_native_source_clean_policy.native import ROOT, read, atomic

def fingerprint(path):
    data=Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        small=list(image.convert('L').resize((9,8)).getdata())
    dhash=sum(int(small[y*9+x]>small[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),dhash64=dhash)

def main():
    paths=set();sources=[]
    for rel in ['experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl','experiments/b99_balanced1500_eval/data/eval.jsonl','experiments/b156_native_source_clean_policy/splits/calibration/generation.jsonl','experiments/b156_native_source_clean_policy/splits/confirmation/generation.jsonl','experiments/b197_fresh_native_reserve/splits/confirmation/generation.jsonl']:
        p=ROOT/rel
        if not p.exists():continue
        sources.append(str(p))
        for r in read(p):paths.update(p['path'] for p in r['candidate_pages'])
    existing=sorted(p for p in paths if Path(p).exists());missing=sorted(paths-set(existing))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:known=list(pool.map(fingerprint,existing))
    atomic(HERE/'KNOWN_EVAL_IMAGE_FINGERPRINTS.json',dict(files=known,missing_paths=missing,metadata_sources=sources))
    rows=[]
    for r in read(HERE/'data/human_train_sources.jsonl'):
        own=fingerprint(r['image']['path']);distance,nearest=min(((own['dhash64']^v['dhash64']).bit_count(),v['path']) for v in known);rows.append(dict(id=r['id'],path=own['path'],sha256=own['sha256'],exact_byte_overlap=any(v['sha256']==own['sha256'] for v in known),nearest_dhash_distance=distance,nearest_known_image=nearest,needs_visual_review=distance<=4))
    atomic(HERE/'PIXEL_OVERLAP_AUDIT.json',dict(known_eval_images=len(known),missing_known_paths=len(missing),train_charts=len(rows),exact_overlap=sum(r['exact_byte_overlap'] for r in rows),near_matches_for_review=sum(r['needs_visual_review'] for r in rows),records=rows,cropped_charts_inside_full_pages_not_certified_by_this_screen=True,semantic_source_identity_not_proven=True,no_evaluation_answers_or_outcomes_used=True))

if __name__=='__main__':main()
