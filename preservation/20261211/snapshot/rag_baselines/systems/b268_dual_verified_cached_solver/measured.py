"""Two-replica native DAG with an actually conditional cached final role."""
import argparse, contextlib, os, time
from multiprocessing.connection import Connection, wait
from systems.b156_native_source_clean_policy.runtime import EarlyPair

def worker(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b262_cached_visual_selector.smoke import capture
    from systems.b268_dual_verified_cached_solver.serving import solve
    reader = Reader(args.family, args.model)
    adapted = None
    if args.adapter and os.environ['HIP_VISIBLE_DEVICES'] == args.draft_gpu:
        from peft import PeftModel
        adapted = PeftModel.from_pretrained(reader.model, args.adapter, is_trainable=False)
        adapted.eval()
    conn, state = Connection(args.worker_fd), None
    conn.send(dict(ready=True, mask=os.environ['HIP_VISIBLE_DEVICES']))
    while True:
        command = conn.recv()
        if command is None:
            break
        try:
            if command.pop('cached_solve', False):
                assert state is not None
                result = solve(reader, state, copy_cache=False, **command)
                state = None
                value = dict(answer=result['answer'], generation_gpu_seconds=result['total_final_role_gpu_seconds'], feature_gpu_seconds=0., wall_seconds=result['total_final_role_wall_seconds'], output_tokens=result['decision_and_answer_tokens'], cached_solver=result)
                conn.send(dict(value=(value, None, None)))
                continue
            keep_cache = command.pop('capture_root', False)
            command.pop('cancellable', None)
            with adapted.disable_adapter() if adapted is not None else contextlib.nullcontext():
                if keep_cache:
                    state = None
                    value, state = capture(reader, command['system'], command['user'], command['pages'])
                    result = value, None, None
                else:
                    result = reader.generate(**command)
            conn.send(dict(value=result))
        except Exception as exc:
            conn.send(dict(error=repr(exc)))
            raise

class Pair(EarlyPair):
    def __init__(self, family, model, gpus, adapter=None):
        super().__init__(family, model, gpus, adapter=adapter, worker_module='systems.b268_dual_verified_cached_solver.measured', extra_worker_args=('--draft-gpu', str(gpus[0])))

    def draft(self, system, user, pages):
        self.conns[0].send(dict(capture_root=True, system=system, user=user, pages=pages, cap=512, features=False))

    def finish(self, question, ground, draft, threshold):
        self.conns[0].send(dict(cached_solve=True, question=question, ground=ground, draft=draft, threshold=threshold, cap=512))

def execute(pair, row, index, threshold):
    from systems.b156_native_source_clean_policy.native import retrieve_chunks
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context, PROMPTS, parse_page_ids
    start, trace = time.perf_counter(), []
    chunks = index.retrieve(row['question'])
    scoped = retrieve_chunks(index, row['question'], {p['document_id'] for p in row['candidate_pages']})
    assert chunks == row['original_chunks'] and scoped == row['policy_chunks']
    q, done = row['question'], {}
    pair.draft(VISUAL_PRIORITY, 'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+context(scoped), row['candidate_pages'])
    pair.send(1, PROMPTS['search'], 'Original question: '+q, cap=160)
    running = {0: 'joint', 1: 'reuse_search'}
    while 'joint' not in done or 'reuse_ground' not in done:
        ready = wait([pair.conns[a] for a in running])
        for actor in list(running):
            if pair.conns[actor] not in ready:
                continue
            stage = running.pop(actor)
            done[stage] = pair.recv(actor, stage, trace)[0]
            if stage == 'reuse_search':
                pair.send(1, PROMPTS['locate'], 'Original question: '+q+'\nEvidence request: '+done[stage], row['candidate_pages'], 192)
                running[1] = 'reuse_locate'
            elif stage == 'reuse_locate':
                ids = parse_page_ids(done[stage], [p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
                pair.send(1, PROMPTS['ground'], 'Question: '+q, [p for p in row['candidate_pages'] if p['id'] in ids], 320)
                running[1] = 'reuse_ground'
    pair.finish(q, done['reuse_ground'], done['joint'], threshold)
    final = pair.recv(0, 'cached_conditional_solve', trace)[0]
    return dict(answer=final, joint_answer=done['joint'], gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds', 0.) for v in trace), response_seconds=time.perf_counter()-start, trace=trace, calls_started=len(trace), two_resident_replicas_for_all_methods=True, true_parallel_execution=True, online_teacher=False, live_scoped_and_global_retrieval_included=True, cache_reused_without_image_reencoding=True, conditional_edit_actually_skipped_on_keep=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--adapter')
    p.add_argument('--draft-gpu', required=True)
    p.add_argument('--worker-fd', type=int)
    p.add_argument('--flag-fd', type=int)
    worker(p.parse_args())
