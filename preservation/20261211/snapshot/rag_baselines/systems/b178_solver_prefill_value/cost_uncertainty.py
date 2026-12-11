"""Hardware-cluster sensitivity for paired timing, separate from QA sources."""
import numpy as np

def by_host(rows,modes,seed=17831):
    hosts=sorted({r['modes']['always_reference']['measurement_provenance']['host'] for r in rows})
    indices={h:[i for i,r in enumerate(rows) if r['modes']['always_reference']['measurement_provenance']['host']==h] for h in hosts}
    rng=np.random.default_rng(seed);draws=[np.concatenate([indices[hosts[i]] for i in rng.integers(len(hosts),size=len(hosts))]) for _ in range(4000)];result={}
    for mode in modes:
        v={field:np.asarray([r['modes'][mode][field] for r in rows]) for field in ['gpu_seconds','response_seconds']}
        b={field:np.asarray([r['modes']['always_reference'][field] for r in rows]) for field in v}
        result[mode]={field:np.percentile([100*(1-v[field][ix].sum()/b[field][ix].sum()) for ix in draws],[2.5,97.5]).tolist() for field in v}
    return dict(hardware_hosts=len(hosts),replicates=4000,paired_saving_percent_cluster95=result)
