"""Reconstruct exact frozen solver inputs, never expose future answers to gate."""
import hashlib,json
from functools import lru_cache
import numpy as np
from systems.b159_native_refinement_value.collect import ROOT,SOURCE
from systems.b139_shared_prefix_controller.run import combine_prompt,extract_sections,SOLVER
HERE=ROOT/'experiments/b178_solver_prefill_value'
KEYS=['correct','factually_correct','complete']

@lru_cache(maxsize=8192)
def loaded(path):return json.loads(path.read_text())


def inputs(family,row,split):
    stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
    prefix=json.loads((SOURCE/'prefix'/split/family/stem).read_text())
    if split=='fit':
        full=json.loads((ROOT/'experiments/b159_native_refinement_value/reference'/family/stem).read_text())
        stages=full['stages']
    else:
        full=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/family/stem).read_text())['reference']
        stages={v['stage']:v for v in full['trace']}
    if family!='q35':
        text=json.loads((SOURCE/'prefix_text'/split/family/stem).read_text())
        system='';user=combine_prompt(row['question'],extract_sections(prefix['raw_prefix']),extract_sections(text['raw_prefix']))
        metadata=[len(row['question']),len(prefix['draft']),len(text['draft']),len(prefix['raw_prefix']),len(text['raw_prefix']),0.]
    else:
        system=SOLVER
        user='Original question:\n'+row['question']+'\n\nDirect visual answer draft:\n'+prefix['draft']+'\n\nGrounded evidence note:\n'+stages['ground']['answer']+'\n\nTextual evidence note:\n'+stages['text']['answer']
        metadata=[len(row['question']),len(prefix['draft']),len(stages['text']['answer']),len(stages['ground']['answer']),0.,1.]
    meta=np.asarray(metadata+[prefix['generation']['output_tokens'],prefix['generation']['max_tokens'],
                              float(bool(prefix['draft'].strip()))],dtype=np.float32)
    return system,user,prefix,stages,meta


def quality(family,qid,split):
    root='direct' if family=='q35' else 'visual'
    pm=loaded(SOURCE/'teacher/MAP.json')
    uid=pm[split+'::'+family+'::'+root+'::'+qid]['primary']
    before=loaded(SOURCE/'teacher/primary'/(uid+'.json'))['judge']
    fullroot=ROOT/'experiments'/('b159_native_refinement_value' if split=='fit' else 'b158_native_continuation_value')
    fm=loaded(fullroot/'teacher/MAP.json');uid=fm[family+'::'+qid]
    after=loaded(fullroot/'teacher/primary'/(uid+'.json'))['judge']
    return np.asarray([int(before[k]) for k in KEYS]),np.asarray([int(after[k]) for k in KEYS])
