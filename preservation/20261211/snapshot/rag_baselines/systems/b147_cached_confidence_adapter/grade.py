"""Use the unchanged anonymous primary grading preparation for frozen B147."""
from pathlib import Path
from systems.b146_cached_confidence_probe import grade as shared
HERE=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b147_cached_confidence_adapter')
shared.HERE=HERE
if __name__=='__main__':shared.main()
