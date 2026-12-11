"""Schedule up to 20 GPU jobs; CPU-only jobs do not consume that budget."""
import subprocess


def requests_gpu(gres):
    value=gres.lower()
    return 'gpu:' in value or 'gres/gpu' in value


def gpu_queue():
    rows=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b'],text=True)
    return [fields[:2] for line in rows.splitlines() if line.strip()
            for fields in [line.split('|')] if requests_gpu(fields[2])]


def main():
    import systems.b332_question_pool.workflow as workflow
    workflow.queue=gpu_queue
    workflow.main()


if __name__=='__main__':main()
