"""Small CPU-only development assembly and calibrated readout/tree fitting."""
import json
import os
from systems.b339_complete_model_suite.common import *


if __name__ == '__main__':
    spec = json.loads((HERE / 'tasks' / (os.environ['SLURM_ARRAY_TASK_ID'] + '.json')).read_text())
    if spec['phase'] == 'assemble_cpu':
        from systems.b339_complete_model_suite.run import assemble_development
        assemble_development()
    elif spec['phase'] == 'postfit_cpu':
        from systems.b339_complete_model_suite.postfit import main
        main(spec['family'])
    else:
        raise ValueError(spec)
