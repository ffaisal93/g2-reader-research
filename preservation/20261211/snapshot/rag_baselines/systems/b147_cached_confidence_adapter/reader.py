"""Only the cached confidence check uses LoRA; every answer call uses base weights."""
from peft import PeftModel
from systems.b146_cached_confidence_probe.reader import ProbeReader

class AdapterProbeReader(ProbeReader):
    def __init__(self,family,model_path,adapter_path):
        super().__init__(family,model_path)
        self.confidence_adapter=PeftModel.from_pretrained(self.model,adapter_path,is_trainable=False).eval()
        self.confidence_adapter.base_model.disable_adapter_layers()
        original=self.model.generate
        def dispatch(*args,**kwargs):
            cached=kwargs.get('past_key_values') is not None
            if cached:self.confidence_adapter.base_model.enable_adapter_layers()
            else:self.confidence_adapter.base_model.disable_adapter_layers()
            try:return original(*args,**kwargs)
            finally:self.confidence_adapter.base_model.disable_adapter_layers()
        self.model.generate=dispatch
