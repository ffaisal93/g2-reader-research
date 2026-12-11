"""Compact read-only progress; source indexing is distinct from test answers."""
import json,subprocess
from systems.b156_native_source_clean_policy.reserve import HERE

def main():
    def load(p):return json.loads(p.read_text()) if p.exists() else None
    families=['q3','q35','gemma4_e4b']
    count=lambda p:len(list(p.glob('*.json')))
    q=subprocess.run(['squeue','-rh','-u','faisalf','-o','%i|%P|%T|%M'],capture_output=True,text=True,check=True).stdout.splitlines()
    print(json.dumps(dict(download=load(HERE/'DOWNLOAD_STATUS.json'),
        coordinator=load(HERE/'COORDINATOR.json'),embedded_pages=len(list((HERE/'embeddings').glob('all/*/page_*.pt'))),
        generation_inputs_ready={s:(HERE/'splits'/s/'INGESTION_READY.json').exists() for s in ['fit','calibration','confirmation']},
        development_prefixes={f:{s:count(HERE/'prefix'/s/f) for s in ['fit','calibration']} for f in families},
        fusion_text_prefixes={f:{s:count(HERE/'prefix_text'/s/f) for s in ['fit','calibration']} for f in ['q3','gemma4_e4b']},
        offline_labels={s:count(HERE/'teacher'/s) for s in ['primary','support']},
        calibration_forward_scores={f:count(HERE/'calibration'/f) for f in families},
        measured_calibration={f:count(HERE/'calibration_serving/timing'/f) for f in families},
        actual_fresh_test_model_answers={f:count(HERE/'confirmation/timing'/f) for f in families},
        fresh_test_policy_frozen=(HERE/'frozen/FINAL_FREEZE.json').exists(),
        user_queue_count=len(q),queue=q),indent=2),flush=True)

if __name__=='__main__':main()
