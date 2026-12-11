import json,time,runpy,subprocess
from systems.b256_graph_evidence_probe.run import HERE
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import queue,submit

def main():
 while len(list((HERE/'micro').glob('*/*.json')))<8:time.sleep(15)
 rows=[json.loads(p.read_text()) for p in (HERE/'micro').glob('*/*.json')];summary=dict(cases=8,all_exact=all(r['all_features_exact'] and r['preflight_exact'] for r in rows),normal_mean_gpu_seconds=sum(r['values']['normal']['gpu_seconds'] for r in rows)/8,graph_mean_gpu_seconds=sum(r['values']['graph']['gpu_seconds'] for r in rows)/8,graph_mean_wall_seconds=sum(r['values']['graph']['wall_seconds'] for r in rows)/8);summary['admitted']=summary['all_exact'] and summary['graph_mean_wall_seconds']<=.5;atomic(HERE/'MICRO_RESULTS.json',summary)
 if not summary['admitted']:return
 statepath=HERE/'FEATURE_JOBS.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(jobs=[])
 while not all(len(list((HERE/'features'/s/f).glob('*.json')))==n for f in ['q3','q35'] for s,n in [('fit',512),('calibration',128)]):
  active={r[0] for r in queue()}
  if not any(any(v.startswith(j+'_') for v in active) for j in state['jobs']):
   for j in state['jobs']:
    statuses=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(x in statuses for x in ['FAILED','OUT_OF_MEMORY']),(j,statuses)
   tasks=[i for i in range(2) if sum(len(list((HERE/'features'/s/['q3','q35'][i]).glob('*.json'))) for s in ['fit','calibration'])<640];j=submit(str(HERE/'frontier/features.sbatch'),tasks)
   if j:state['jobs'].append(j);atomic(statepath,state)
  time.sleep(20)
 runpy.run_module('systems.b256_graph_evidence_probe.train',run_name='__main__')
if __name__=='__main__':main()
