"""Shared reader: exact original linear modules for answers, LoRA for policy only."""
import time
from peft import PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from systems.b138_state_aware_cascade.runner import Reader
from systems.b151_evidence_value_policy.train import encoded,probability

class ValueReader(Reader):
    def __init__(self,family,model_path,adapter_path=None):
        super().__init__(family,model_path);self.swaps=[];self._policy_active=None
        if adapter_path:
            self.policy_adapter=PeftModel.from_pretrained(self.model,adapter_path,is_trainable=False).eval()
            for name,module in list(self.model.named_modules()):
                if isinstance(module,BaseTunerLayer):
                    assert hasattr(module,'base_layer')
                    parent_name,attribute=name.rsplit('.',1);parent=self.model.get_submodule(parent_name);self.swaps.append((parent,attribute,module,module.base_layer))
            assert self.swaps,'Expected language-only LoRA modules'
        self.set_policy(False)
    def set_policy(self,active):
        if self._policy_active==active:return
        for parent,name,adapter,base in self.swaps:setattr(parent,name,adapter if active else base)
        self._policy_active=active
    def generate(self,*args,**kwargs):
        self.set_policy(False)
        return super().generate(*args,**kwargs)
    def decide(self,question,draft,visual,text):
        tick=time.perf_counter();self.set_policy(True)
        try:value=probability(self,encoded(self,dict(question=question,draft=draft,visual=visual,text=text,id='online_policy')))
        finally:self.set_policy(False)
        wall=time.perf_counter()-tick
        return {'answer':'A' if value['probability_A']>=.5 else 'B','policy_score':value['probability_A'],'input_tokens':value['input_tokens'],'output_tokens':0,'generation_gpu_seconds':value['gpu_seconds'],'feature_gpu_seconds':0.,'wall_seconds':wall,'classification_forward_only':True,'policy_gpu_seconds':value['gpu_seconds'],'reading_base_modules_restored':not self._policy_active,'adapter_linear_modules':len(self.swaps),'score_definition':value['score_definition']}
