"""Cached small policy forward; no full-route work starts before its decision."""
import argparse, hashlib, mmap, time
from multiprocessing.connection import Connection
from pathlib import Path
from systems.b156_native_source_clean_policy.runtime import EarlyPair, execute as full_execute


def worker(a):
    import torch
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b175_cached_value_prompt.core import draft_cache, policy_inputs, soft_forward, ab_ids
    reader = Reader(a.family, a.model); reader.model.requires_grad_(False)
    saved = torch.load(a.policy, map_location='cpu', weights_only=False)
    assert not saved['smoke'] and saved['completed_steps'] == 64
    delta = saved['delta'].detach(); ids = ab_ids(reader)
    flag = mmap.mmap(a.flag_fd, 1); conn = Connection(a.worker_fd)
    class Cancel:
        def is_set(self): return flag[0] != 0
    conn.send(dict(ready=True, mask=__import__('os').environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd = conn.recv()
        if cmd is None: break
        try:
            if cmd.pop('cheap', False):
                value, answer, state, prompt = draft_cache(reader, cmd['row'])
                probability = None; gpu = wall = 0.
                if answer.strip() and cmd['policy']:
                    torch.cuda.synchronize(); start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    tick=time.perf_counter();start.record()
                    inputs=policy_inputs(reader,state,prompt,train=False)
                    with torch.inference_mode():
                        logits=soft_forward(reader,inputs,delta)
                        probability=float(torch.softmax(logits[ids],dim=-1)[0].cpu())
                    end.record();torch.cuda.synchronize();gpu=start.elapsed_time(end)/1000;wall=time.perf_counter()-tick
                    del inputs,logits
                del state
                conn.send(dict(cheap=dict(generation=value,answer=answer,eligible=bool(answer.strip()),
                    input_sha256=hashlib.sha256(prompt.encode()).hexdigest()),probability_continue=probability,
                    policy_gpu_seconds=gpu,policy_wall_seconds=wall))
            else:
                cancel=cmd.pop('cancellable',False)
                conn.send(dict(value=reader.generate(**cmd,cancel_event=Cancel() if cancel else None)))
        except Exception as error:
            conn.send(dict(error=repr(error))); raise


class Pair(EarlyPair):
    def __init__(self,family,model,gpus,head):
        path=Path(head['policy_path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==head['policy_sha256']
        super().__init__(family,model,gpus,worker_module=__name__,extra_worker_args=('--policy',str(path)))

    def cheap(self,row,policy=True):
        observed={k:row[k] for k in ['question','original_chunks','candidate_pages']}
        self.conns[0].send(dict(cheap=True,row=observed,policy=policy));reply=self.conns[0].recv()
        if 'error' in reply:raise RuntimeError(reply['error'])
        return reply


def execute(pair,head,row,index,mode='adaptive'):
    if mode=='always_reference':return full_execute(pair,dict(profile=head['profile']),row,index,'always_reference')
    assert mode in ['adaptive','cheap_only','nonempty_gate']
    tick=time.perf_counter();pair.flag[0]=0;chunks=index.retrieve(row['question'])
    assert chunks==row['original_chunks']
    class SharedRetrieval:
        def retrieve(self,query):return chunks if query==row['question'] else index.retrieve(query)
    reply=pair.cheap(row,policy=mode=='adaptive');v=reply['cheap'];gen=v['generation'];p=reply['probability_continue']
    accepted=mode=='cheap_only' or (v['eligible'] and (mode=='nonempty_gate' or (p is not None and p<head['threshold'])))
    cost=gen['generation_gpu_seconds']+reply['policy_gpu_seconds'];elapsed=time.perf_counter()-tick
    trace=[dict(stage='cheap_text',actor=0,**gen)]
    if p is not None:trace.append(dict(stage='cached_policy',actor=0,generation_gpu_seconds=reply['policy_gpu_seconds'],
        output_tokens=0,classification_forward_only=True,wall_seconds=reply['policy_wall_seconds']))
    if accepted:
        result=dict(answer=v['answer'].strip(),profile=head['profile'],exit_stage='cheap_text',response_seconds=elapsed,
            service_seconds=elapsed,answer_ready_seconds=elapsed,gpu_seconds=cost,calls_started=1,trace=trace,visual_reader_started=False)
    else:
        result=full_execute(pair,dict(profile=head['profile']),row,SharedRetrieval(),'always_reference')
        result=dict(result,exit_stage='full_after_cheap',gpu_seconds=result['gpu_seconds']+cost,calls_started=result['calls_started']+1,
            trace=trace+result['trace'],response_seconds=time.perf_counter()-tick,service_seconds=time.perf_counter()-tick,
            answer_ready_seconds=result['answer_ready_seconds']+elapsed,visual_reader_started=True)
    result.update(cheap_answer=v['answer'],cheap_input_sha256=v['input_sha256'],probability_continue=p,
        policy_forwards=int(p is not None),policy_gpu_seconds=reply['policy_gpu_seconds'],
        sequential_cheap_before_any_visual_work=True,fallback_program_unchanged=True,
        two_gpu_replicas_available=True,online_teacher=False,
        cost_scope='Active GPU generation plus cached policy forward; rejected cheap work charged; original retrieval shared with fallback; IPC and input preparation included in response latency. Not allocated billing or energy.')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True)
    p.add_argument('--policy',required=True);p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True)
    worker(p.parse_args())


if __name__=='__main__':main()
