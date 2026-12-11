"""Select a value-probe implementation on development only, uniformly per family."""
import hashlib,json
from systems.b159_native_refinement_value.collect import HERE
from systems.b156_native_source_clean_policy.native import atomic

def main():
    report=json.loads((HERE/'VALUE_PROBE_COMPARISON.json').read_text());selected={}
    for family,summary in report['models'].items():
        options={'full':summary,'metadata':summary['zero_forward_metadata_control']}
        kind=max(options,key=lambda k:(options[k]['best']['unstarted_work_net_gpu_forecast'],options[k]['best']['exits'],k=='metadata'))
        choice=options[kind];allowed=set(choice['best']['enabled_roots'])
        # Serving receives only thresholds, never calibration question lists.
        nodes={root:dict(enabled=root in allowed,margin=value['margin']) for root,value in choice['nodes'].items()}
        weights=HERE/'heads'/family/('metadata_value.npz' if kind=='metadata' else 'value.npz')
        value=dict(family=family,kind='value',feature_kind=kind,value_path=str(weights),
            value_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),nodes=nodes,
            profile='full' if family=='q35' else 'fusion',prefix='direct' if family=='q35' else 'visual',
            selection_rule='Maximize conservative net GPU forecast among two predeclared value-probe implementations; ties prefer more exits then no extra forward. Thresholds have zero observed relative calibration harm.',
            source_target_control_excluded_from_primary_selection=True,confirmation_used=False,
            empirical_cost_or_independent_success_demonstrated=False)
        atomic(HERE/'calibrated'/family/'selected.json',value);selected[family]=value
    atomic(HERE/'calibrated/SELECTION.json',dict(models=selected,scope='Development forecast only; actual execution must pass before confirmation.'))
    return selected

if __name__=='__main__':main()
