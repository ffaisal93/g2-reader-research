"""Offline teacher launch repair; original frozen inference files remain intact."""
import time
import systems.b330_scope_deployment.workflow as original

stock_submit=original.submit


def submit(script,indices):
    if script in ['grade.sbatch','full_grade.sbatch','concurrency_grade.sbatch']:
        script=script.replace('.sbatch','_hip.sbatch')
    return stock_submit(script,indices)


if __name__=='__main__':
    original.submit=submit
    while not original.step():time.sleep(20)
