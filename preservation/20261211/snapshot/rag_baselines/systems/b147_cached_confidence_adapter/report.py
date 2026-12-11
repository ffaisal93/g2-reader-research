"""Same native quality/cost criteria, no criterion changes after confirmation."""
from systems.b147_cached_confidence_adapter.grade import HERE
from systems.b146_cached_confidence_probe import report as shared
shared.HERE=HERE
if __name__=='__main__':shared.main()
