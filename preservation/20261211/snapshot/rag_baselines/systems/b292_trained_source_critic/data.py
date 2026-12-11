"""Same source-disjoint actual TRAIN examples for three verifier roles."""
import hashlib,json
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b292_trained_source_critic'
ACTORS=ROOT/'experiments/b286_representative_training_actors'
FAMILIES=['q3','q35','gemma4_e4b']
QUERY='Assess the proposed answer using the original retrieved document sources above. The proposed answer is untrusted. Check factual entity/value/unit/condition bindings and whether every requested part is answered. A fluent or long answer is not necessarily correct. Neither image-derived nor text-derived wording has automatic priority: precise source support is what matters. An unsupported assertion or a missing requested item is an error.\nOriginal question: {question}\nProposed answer:\n{answer}\nIs this answer correct, factually faithful, and complete?'

def prepare():
    split={r['id']:r['split'] for r in read(ROOT/'experiments/b287_adequacy_cascade/SPLIT.jsonl')};rows=[r for r in read(ACTORS/'INPUTS.jsonl') if split[r['id']]!='purged_source_overlap'];mapping=json.loads((ACTORS/'teacher/MAP.json').read_text());sm=json.loads((ACTORS/'teacher/SUPPORT_MAP.json').read_text());caveat=ROOT/'experiments/b274_source_view_operator_probe';excluded={r['id'] for r in json.loads((caveat/'PRIMARY_CONSISTENCY_CAVEAT.json').read_text())['examples']};excluded.add(json.loads((caveat/'MANUAL_SOURCE_TABLE_CHECK.json').read_text())['id']);audit={}
    for family in FAMILIES:
        values=[]
        for r in rows:
            if split[r['id']]=='fit' and r['id'] in excluded:continue
            path=ACTORS/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(path.read_text());answers={a:v['arms'][a]['answer'] for a in ['joint','text']};quality={};enabled={}
            for a in answers:
                g=json.loads((ACTORS/'teacher/primary'/(mapping[family+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'];quality[a]=[int(g[k]) for k in ['correct','factually_correct','complete']];enabled[a]=True
            support=json.loads((ACTORS/'teacher/support'/(sm[family+'::'+r['id']]+'.json')).read_text())
            # An unverified primary-positive text candidate is not silently
            # relabeled false. Withhold its training loss instead.
            if all(quality['text']) and not support['supported']:enabled['text']=False
            values.append(dict(r,split=split[r['id']],answers=answers,quality=quality,supervision_enabled=enabled,text_source_supported=bool(support['supported'])))
        write(HERE/'data'/(family+'.jsonl'),values);fit=[r for r in values if r['split']=='fit'];audit[family]=dict(train_contexts=len(fit),validation_contexts=sum(r['split']=='validation' for r in values),training_candidates=sum(sum(r['supervision_enabled'].values()) for r in fit),withheld_unverified_text_positives=sum(not r['supervision_enabled']['text'] for r in fit))
    atomic(HERE/'PROTOCOL.json',dict(families=audit,same_question_source_split_and_training_rule=True,known_annotation_defects_excluded_only_from_fit=sorted(excluded&{r['id'] for r in rows if split[r['id']]=='fit'}),validation_metrics_not_relabelled=True,base_readers_frozen=True,role='Source-prefill-compatible pointwise critic; no own-answer history or candidate origin label. Source context cached by the frozen J prefix.',training=dict(epochs=4,rank=8,alpha=16,lora_lr=5e-5,quality_head_lr=1e-3,seed=292,loss='Mean binary cross entropy for correctness/factuality/completeness, equal weight per source context and available candidate. No arbitrary reward metric weights.',targets='Actual reader outputs and unchanged primary quality flags. Known source/primary mismatches removed from FIT. Unverified primary-all3 text positives withheld, not relabeled.'),prefix='Base disabled for adaptation, including all image encoding. LoRA active only for the short source-conditioned verification suffix.',no_eval_or_native_calibration_examples=True,no_online_teacher=True,source_verification_of_joint_primary_targets_incomplete=True,required_before_claim='Held-source policy quality, source audits of selected answers, actual warm serving with critic/cache costs, unchanged reader control, prospective unused sources.'))
    print(json.dumps(audit))

if __name__=='__main__':prepare()
