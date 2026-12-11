"""A late, CPU-only continuation-value check on completed evidence branches."""
import hashlib,time
import numpy as np
from systems.b159_native_refinement_value.runtime import EarlyPair as PreviousPair,risk_score
from systems.b159_native_refinement_value.collect import observable_tail
from systems.b163_late_refinement_value.train import features
from systems.b104_visdom_reader.run_visdom import extract_sections

class EarlyPair(PreviousPair):
    def __init__(self,family,model,gpus,value_path,feature_kind='full',late_path=None):
        self.family=family;self.late_weights=dict(np.load(late_path)) if late_path else None
        super().__init__(family,model,gpus,value_path,feature_kind)
    def decide_late(self,row,roots,done,trace,configuration):
        assert 'solve' not in done,'Late check must precede the solver'
        if self.family=='q35':notes=[done['ground'],done['text']]
        else:
            notes=[]
            for root in ['visual','text']:
                parts=extract_sections(done[root]);notes.append(parts['Evidence']+'\n'+parts['Answer'])
        checks=[];accepted=[];dummy=dict(logit_margin=0.,AB_mass=0.,input_tokens=0)
        for root,draft in roots.items():
            if not draft.strip():continue
            tick=time.perf_counter();stage='prefix' if root=='direct' else root
            generation=next(v for v in trace if v['stage']==stage)
            metadata=observable_tail(row,root,generation,draft,dummy)[3:]
            x=features(row['question'],draft,notes,metadata);score=risk_score(x,self.late_weights)
            checks.append(dict(stage='policy_late_'+root,root=root,policy_score=score,
                generation_gpu_seconds=0.,feature_gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,
                input_tokens=0,output_tokens=0,classification_forward_only=True,no_additional_model_forward=True,
                feature_sha256=hashlib.sha256(x.tobytes()).hexdigest(),late_gate_uses_only_already_generated_branches=True))
            if score>=configuration['thresholds'].get(root,1e30):accepted.append((score,root=='visual',root))
        return (max(accepted)[2] if accepted else None),checks
