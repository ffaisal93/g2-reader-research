from systems.b359_gemma_original_reproduction.common import *
from systems.b359_gemma_original_reproduction.runtime import report
if __name__=='__main__':
 value=report();atomic(HERE/'FINAL_RESULTS.json',value)
