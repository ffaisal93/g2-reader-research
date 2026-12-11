"""Read-only progress and error watch for the active experiment controllers."""
import collections
import json
import subprocess
import time
from pathlib import Path

from systems.b345_candidate_checker_retraining.common import ROOT


def main():
    seen = {}
    started = time.time()
    names = ['b339_complete_model_suite', 'b344_check_refine_candidate_pilot', 'b345_candidate_checker_retraining', 'b346_matched_warm_timing', 'b347_visual_text_confirmation']
    for _ in range(200):
        snapshot = dict(time=time.strftime('%H:%M:%S'))
        for name in names:
            p = ROOT / 'experiments' / name
            state = json.loads((p / 'STATE.json').read_text())
            value = dict(phase=state['phase'], tasks=state.get('completed_tasks'), status_age_s=round(time.time()-state['unix']))
            if name.startswith('b339'):
                value['qa32b'] = state.get('completed_qa_by_model', {}).get('q3vl_32b')
                result = json.loads((p / 'RESULTS.json').read_text())
                value['scored_cells'] = result.get('complete_cells')
            if name.startswith('b345'):
                value.update(source_records=len(list((p / 'source_teacher').glob('*/*/*.json'))),
                    trained=len(list((p / 'training').glob('*/TRAINING_COMPLETE.json'))),
                    features=len(list((p / 'features').glob('*/*.npz'))),
                    frozen=len(list((p / 'frozen').glob('*_FROZEN.json'))),
                    answers=len(list((p / 'variant_runs').glob('*/full/*/*.json'))))
                steps = collections.defaultdict(list)
                for progress in (p / 'training').glob('*/PROGRESS.json'):
                    v = json.loads(progress.read_text())
                    steps[progress.parent.name.split('__')[0]].append(round(100*v['step']/v['total_steps']))
                value['training_percent_range'] = {family:[min(v),max(v)] for family,v in steps.items()}
            if name.startswith('b346'):
                value['timed_question_records'] = len(list((p / 'full').glob('*/*.json')))
            if name.startswith('b347'):
                value['confirmation_records'] = {f:len(list((p / 'replay/full' / f).glob('*.json'))) for f in ['q3','q35']}
            error = state.get('last_error')
            if error and seen.get(name) != error:
                seen[name] = error
                snapshot.setdefault('controller_errors', {})[name] = error[-1600:]
            for f in (p / 'logs').glob('job-*.err'):
                stat = f.stat()
                if stat.st_mtime < started - 180:
                    continue
                size = stat.st_size
                if seen.get(f) == size:
                    continue
                seen[f] = size
                with f.open('rb') as stream:
                    if size > 2500:
                        stream.seek(size-2500)
                    tail = stream.read().decode('utf-8', errors='replace')
                if any(token in tail for token in ['Traceback', 'out of memory', 'FATAL:', 'AssertionError']):
                    snapshot.setdefault('new_errors', []).append(dict(experiment=name, file=f.name, tail=tail[-1800:]))
            snapshot[name[:4]] = value
        raw = subprocess.check_output(['squeue', '-h', '-r', '-u', 'faisalf', '-o', '%T|%b'], text=True)
        snapshot['gpu_jobs'] = dict(collections.Counter(line.split('|')[0] for line in raw.splitlines() if 'gpu' in line.lower()))
        print(json.dumps(snapshot), flush=True)
        if all((ROOT / 'experiments' / name / 'FINAL_AUDIT.json').exists() for name in names):
            return
        time.sleep(55)


if __name__ == '__main__':
    main()
