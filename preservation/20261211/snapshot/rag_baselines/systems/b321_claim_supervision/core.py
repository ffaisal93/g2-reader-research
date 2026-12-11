"""Train-only localized factual feedback, unchanged online three-score query."""
import torch
from systems.b277_cached_source_fusion.run import prepared
from systems.b292_trained_source_critic.data import QUERY
from systems.b175_cached_value_prompt.core import recurrent_assignment
def forward_losses(reader,head,claim_head,state,question,answer,quality,spec):
    query=QUERY.format(question=question,answer=answer);x,_=prepared(reader,state,query)
    if reader.family=='q35':recurrent_assignment(x['past_key_values'])
    captured={}
    def hook(module,args,output):captured['h']=output[0]
    handle=reader.norm.register_forward_hook(hook)
    try:out=reader.model(**x,return_dict=True)
    finally:handle.remove()
    h=captured['h'];logits=head(h[-1].to(head.weight.dtype));main=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(quality,device=logits.device,dtype=logits.dtype));aux=None
    if spec:
        sentinel='SOURCEFUSIONBOUNDARY277';messages=[dict(role='user',content='Question'),dict(role='assistant',content=sentinel),dict(role='user',content=query)];rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);suffix=rendered.split(sentinel,1)[1];encoded=reader.processor.tokenizer(suffix,add_special_tokens=False,return_offsets_mapping=True);assert encoded['input_ids']==x['input_ids'][0].tolist(),'Auxiliary offsets do not match the actual cached query';start=suffix.index(query);body_start=start+len(QUERY.split('{answer}',1)[0].format(question=question));assert suffix[body_start:body_start+len(answer)]==answer
        targets={}
        for s in spec:
            end=body_start+s['end'];valid=[i for i,(a,b) in enumerate(encoded['offset_mapping']) if b>a and a<end and b>body_start];assert valid,'No token covers supervised claim endpoint'
            selected=valid if s.get('all_tokens') else [valid[-1]]
            for index in selected:
                assert index<h.shape[0]
                if index in targets:assert targets[index]==s['error']
                targets[index]=s['error']
        ids=sorted(targets);values=claim_head(h[ids].to(claim_head.weight.dtype)).squeeze(-1);aux=torch.nn.functional.binary_cross_entropy_with_logits(values,torch.tensor([targets[i] for i in ids],device=values.device,dtype=values.dtype))
    del out,x
    return main,aux
