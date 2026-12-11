"""Small source-disjoint TRAIN pilot for order-balanced observed choice."""
import csv,hashlib,json,math,re
from pathlib import Path
from collections import defaultdict
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b276_unanchored_cached_choice.run import DATA,FAMILIES
HERE=ROOT/'experiments/b279_order_balanced_source_selector'
CHART=ROOT/'experiments/b270_human_chart_training'

def digest(s):return hashlib.sha256(('source-selector279'+s).encode()).hexdigest()
def docs(r):return {r['source_group_id']}|{p['document_id'] for p in r['candidate_pages']}|{c['document_id'] for c in r['policy_chunks']}

def main():
    rows=read(DATA/'INPUTS.jsonl');parents=list(range(len(rows)));seen={}
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,r in enumerate(rows):
        for d in docs(r):
            if d in seen:parents[find(i)]=find(seen[d])
            else:seen[d]=i
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[find(i)].append(r)
    groups=sorted(groups.values(),key=lambda rs:digest('|'.join(sorted(r['id'] for r in rs))))
    dp={(0,0):[]}
    for i,group in enumerate(groups):
        a=sum(r['stratum']=='prose' for r in group);b=len(group)-a
        for (x,y),path in list(dp.items()):
            if x+a<=16 and y+b<=16:dp.setdefault((x+a,y+b),path+[i])
    selected={r['id'] for i in dp[(16,16)] for r in groups[i]};train=[r for r in rows if r['id'] in selected];check=[r for r in rows if r['id'] not in selected]
    train_docs=set().union(*(docs(r) for r in train));check_docs=set().union(*(docs(r) for r in check));assert len(train)==len(check)==32 and not train_docs&check_docs
    # Explicitly documented annotation defects are not supervision targets.
    caveats=json.loads((DATA/'PRIMARY_CONSISTENCY_CAVEAT.json').read_text());excluded={r['id'] for r in caveats['examples']};actual_train=[r for r in train if r['id'] not in excluded]
    mapping=json.loads((DATA/'teacher/MAP.json').read_text());public=[];chart_inputs={r['id']:r for r in read(CHART/'splits/fit/generation.jsonl')}
    def number(s):
        t=str(s).strip().replace(',','');return float(t) if re.fullmatch(r'[-+]?\d+(?:\.\d+)?',t) else None
    for r in read(CHART/'data/human_train_sources.jsonl'):
        g=number(r['reference_answer'])
        if g is None or not math.isfinite(g):continue
        table=list(csv.reader(Path(r['underlying_table']['path']).open()));alternatives=[]
        for i,row in enumerate(table):
            for k,cell in enumerate(row):
                value=number(cell)
                if value is None or abs(value-g)>1e-6:continue
                cells=table[0] if i==0 else [line[k] for line in table[1:] if len(line)>k]
                alternatives.extend(v for s in cells if (v:=number(s)) is not None and math.isfinite(v) and abs(v-g)>1e-6 and (g==0 or .25<=abs(v/g)<=4))
        raw=r['reference_answer'].strip();plain=raw.replace(',','');decimals=len(plain.split('.')[1]) if '.' in plain else 0
        alternatives=[v for v in alternatives if abs(v-round(v,decimals))<1e-6 and (1900<=g<=2100 and g.is_integer() or abs(v-g)>=max(1e-6,.05*abs(g)))]
        if not alternatives:continue
        alternative=min(alternatives,key=lambda v:(abs(v-g),v));negative=format(alternative,(',' if ',' in raw else '')+'.'+str(decimals)+'f');assert number(negative)!=g
        public.append(dict(chart_inputs[r['id']],native=False,split='fit',answers=dict(joint=raw,text=negative),quality=dict(joint=[1,1,1],text=[0,0,1]),label_source='Official human ChartQA TRAIN scalar answer versus a different visible value in the same table column (or another numeric header). Table used only offline to construct a negative, never as reader input.',table_path=r['underlying_table']['path']))
    assert public
    audits={}
    for family in FAMILIES:
        values=[]
        for split,items in [('fit',actual_train),('check',check)]:
            for r in items:
                name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';answers={};quality={}
                for arm,key in [('joint_neutral','joint'),('text_neutral','text')]:
                    answers[key]=json.loads((DATA/'records'/family/arm/name).read_text())['generation']['answer'];j=json.loads((DATA/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'];quality[key]=[int(j[k]) for k in ['correct','factually_correct','complete']]
                values.append(dict(r,native=True,split=split,answers=answers,quality=quality))
        values.extend(public);write(HERE/'data'/(family+'.jsonl'),values);fit=[r for r in values if r['split']=='fit'];audits[family]=dict(native_fit=len(actual_train),human_chart_pairs=len(public),native_check=len(check),unequal_utility_pairs=sum(sum(r['quality']['joint'])!=sum(r['quality']['text']) for r in fit),tie_pairs=sum(sum(r['quality']['joint'])==sum(r['quality']['text']) for r in fit))
    atomic(HERE/'FOLDS.json',dict(train_questions=[r['id'] for r in train],actual_train_questions=[r['id'] for r in actual_train],check_questions=[r['id'] for r in check],train_documents=sorted(train_docs),check_documents=sorted(check_docs),no_source_document_overlap_including_retrieved_distractors=True,components=len(groups),component_sizes=[len(g) for g in groups],metadata_only_split=True,prior_zero_shot_64_case_results_already_observed=True,not_a_fresh_evaluation=True,known_annotation_defects_excluded_from_weight_updates=sorted(excluded&selected)))
    atomic(HERE/'PROTOCOL.json',dict(families=audits,why='Measured pair ordering dominates frozen-choice decisions. Train identical observed pairs in both orders, without own draft history.',method='Same base checkpoint, r8 alpha16 language-linear LoRA active only after frozen source prefill. One epoch, lr5e-5. Every context contributes both candidate orders in the same optimizer update.',target='Utility is arithmetic mean of original strict/factual/complete labels. Soft target p(B)=(1+U_B-U_A)/2. Reverse order reverses target. Ties target0.5. No per-class or hand-picked metric weights.',deployment='Two short cached-source pair queries, reversed order. Choose independent text answer only if forward B-minus-A logit minus reverse B-minus-A logit is positive; otherwise copy joint. Threshold0 fixed, no check tuning.',auxiliary='Official human TRAIN chart scalar positives and same-column visible wrong-value negatives. Both scalar candidates cover the requested scalar slot; correct/factual differ. Underlying tables never enter online prompts.',no_eval_records_in_weight_updates=True,no_generation_loss=True,no_teacher_online=True,no_new_student_answer_generations=True,no_claim_of_quality_or_serving_success=True))
    print(json.dumps(audits))

if __name__=='__main__':main()
