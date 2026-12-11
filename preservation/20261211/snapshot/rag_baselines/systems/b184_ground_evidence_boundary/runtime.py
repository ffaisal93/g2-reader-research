"""Same full DAG; terminate textual grounding before its reference footer."""
from pathlib import Path
from systems.b156_native_source_clean_policy.runtime import *
from systems.b177_role_boundary_pipeline.run import stop_reference,evidence_only


def worker(a):
    from systems.b138_state_aware_cascade.runner import Reader
    reader=Reader(a.family,a.model);conn=Connection(a.worker_fd)
    conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd=conn.recv()
        if cmd is None:break
        try:
            if cmd.pop('field_boundary',False):
                v=stop_reference(reader,cmd['user']);v['raw_before_field_projection']=v['answer'];v['answer']=evidence_only(v['answer'])
                v['reference_footer_stop_enabled']=True;conn.send(dict(value=(v,None,None)))
            else:
                cmd.pop('cancellable',False);conn.send(dict(value=reader.generate(**cmd)))
        except Exception as error:conn.send(dict(error=repr(error)));raise


class Pair(EarlyPair):
    def __init__(self,family,model,gpus):
        assert family=='q35';self.boundary_enabled=False
        super().__init__(family,model,gpus,worker_module=__name__)
    def send(self,actor,system,user,pages=None,cap=512,features=False,cancellable=False):
        if self.boundary_enabled and system==TEXT_SYSTEM:
            self.conns[actor].send(dict(field_boundary=True,user=user))
        else:super().send(actor,system,user,pages,cap,features,cancellable)


def run(pair,row,index,mode):
    pair.boundary_enabled=mode=='evidence_boundary'
    return execute(pair,dict(profile='full'),row,index,'always_reference')


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True)
    p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True);worker(p.parse_args())


if __name__=='__main__':main()
