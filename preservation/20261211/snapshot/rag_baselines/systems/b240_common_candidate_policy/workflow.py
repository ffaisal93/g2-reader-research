import json,time
from systems.b240_common_candidate_policy.run import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit
while not all(len(list((ROOT/'experiments/b242_compact_location_calibration/records'/f).glob('*.json')))==128 for f in ['q3','q35']):time.sleep(15)
j=None
while j is None:
 j=submit(str(HERE/'frontier/run.sbatch'),[0,1])
 if j is None:time.sleep(20)
atomic(HERE/'JOB.json',dict(job=j))
