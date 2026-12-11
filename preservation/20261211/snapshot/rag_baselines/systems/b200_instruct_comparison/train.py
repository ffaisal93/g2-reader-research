"""Reuse the established audited LoRA trainer with thinking explicitly off."""
import systems.b94_2b_candidate_selector.train_selector as base

class ThinkingOff:
    def __init__(self,processor):self.wrapped=processor
    def __getattr__(self,name):return getattr(self.wrapped,name)
    def __call__(self,*args,**kwargs):return self.wrapped(*args,**kwargs)
    def apply_chat_template(self,*args,**kwargs):
        kwargs['enable_thinking']=False
        return self.wrapped.apply_chat_template(*args,**kwargs)

class Collator(base.Collator):
    def __init__(self,processor,*args,**kwargs):super().__init__(ThinkingOff(processor),*args,**kwargs)

base.Collator=Collator
if __name__=='__main__':base.main()
