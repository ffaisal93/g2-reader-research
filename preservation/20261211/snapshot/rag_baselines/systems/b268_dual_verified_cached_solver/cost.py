"""Matched warm serving only after the development policy is frozen."""
import argparse, hashlib, json, os, socket, time
from systems.b268_dual_verified_cached_solver.data import HERE, SOURCE, BANK
from systems.b268_dual_verified_cached_solver.measured import Pair, execute
from systems.b194_joint_reuse_value.runtime import execute as reference_execute
from systems.b139_shared_prefix_controller.run import bm
from systems.b156_native_source_clean_policy.native import read, atomic

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--gpus', required=True)
    p.add_argument('--shard-index', type=int, required=True)
    p.add_argument('--num-shards', type=int, default=16)
    args = p.parse_args()
    selected = json.loads((HERE / 'POLICY_RESULTS.json').read_text())['selected'][args.family]
    assert selected['eligible'], 'Do not time an unqualified policy as a success candidate'
    config = json.loads((HERE / 'frozen' / args.family / 'selected.json').read_text())
    pool = {r['id']: r for r in read(SOURCE / 'splits/calibration/generation.jsonl')}
    ids = sorted(config['check_ids'], key=lambda q: hashlib.sha256(('conditional-cost268'+q).encode()).hexdigest())[:32]
    bm.CHUNKS = SOURCE / 'splits/calibration/corpus'
    index, masks = bm.BM25('all'), list(map(int, args.gpus.split(',')))
    reference = Pair(args.family, args.model, masks)
    adaptive = Pair(args.family, args.model, masks, adapter=str(HERE/'training'/args.family/'adapter') if config['mode']=='trained' else None)
    try:
        for rank in range(args.shard_index, len(ids), args.num_shards):
            qid, row = ids[rank], pool[ids[rank]]
            name = hashlib.sha256(qid.encode()).hexdigest()+'.json'
            dest = HERE / 'cost' / args.family / name
            if dest.exists():
                continue
            if time.time() > float(os.environ.get('SERVE_DEADLINE_UNIX', 'inf'))-90:
                break
            order = ['reference', 'adaptive'] if rank % 2 == 0 else ['adaptive', 'reference']
            warm, values = {}, {}
            for phase in ['warmup', 'measured']:
                for mode in order:
                    value = reference_execute(reference, row, index, 'always_full') if mode=='reference' else execute(adaptive, row, index, config['threshold'])
                    value['measurement_provenance'] = dict(job=os.environ.get('SLURM_JOB_ID'), host=socket.gethostname(), gpu_masks=reference.masks)
                    (warm if phase=='warmup' else values)[mode] = value
            bank = json.loads((BANK/'states/calibration'/args.family/name).read_text())
            observed = json.loads((HERE/'calibration'/args.family/config['mode']/name).read_text())
            expected = observed['edit_answer'] if observed['probability_B'] > config['threshold'] else bank['joint_answer']
            checks = dict(reference_answer_exact=values['reference']['answer']==(bank['reference_answer'] or bank['joint_answer']), conditional_answer_matches_calibration=values['adaptive']['answer']==expected, same_joint_answer=values['reference']['joint_answer']==values['adaptive']['joint_answer']==bank['joint_answer'])
            for mode, value in values.items():
                stages = {r['stage']: r['answer'] for r in value['trace']}
                checks[mode+'_planner_exact'] = all(stages['reuse_'+s] == bank['stages'][s]['answer'] for s in ['search', 'locate', 'ground'])
                checks[mode+'_warm_parity'] = {r['stage']:r['answer'] for r in warm[mode]['trace']} == stages
            atomic(dest, dict(id=qid, family=args.family, source_group_id=row['source_group_id'], policy=config, order=order, modes=values, warmup=warm, checks=checks, timing_panel_chosen_by_hash_not_quality_or_decision=True, model_load_excluded=True, duplicate_idle_replicas_resident_for_counterbalancing=True))
            assert all(checks.values()), checks
            print(json.dumps(dict(id=qid, family=args.family, actual_conditional_cost_recorded=True)), flush=True)
    finally:
        adaptive.close()
        reference.close()

if __name__ == '__main__':
    main()
