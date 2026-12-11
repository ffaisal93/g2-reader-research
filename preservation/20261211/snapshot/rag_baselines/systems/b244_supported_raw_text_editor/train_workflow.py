import json,time
from systems.b244_supported_raw_text_editor.data import HERE
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit
while not (HERE/'DATA_AUDIT.json').exists():time.sleep(20)
audit=json.loads((HERE/'DATA_AUDIT.json').read_text());assert all(v['edit']>=16 for v in audit['families'].values()),'Insufficient supported EDIT coverage; no student training.'
j=None
while j is None:
 j=submit(str(HERE/'frontier/train.sbatch'),[0,1])
 if j is None:time.sleep(20)
atomic(HERE/'TRAIN_JOB.json',dict(job=j,epoch=1,training_only=True,confirmation_used=False))
while not all((HERE/'adapters'/f/'TRAINING_COMPLETE.json').exists() for f in ['q3','q35']):time.sleep(20)
j=None
while j is None:
 j=submit(str(HERE/'frontier/eval.sbatch'),[0,1])
 if j is None:time.sleep(20)
atomic(HERE/'CALIBRATION_JOB.json',dict(job=j,confirmation_used=False))
