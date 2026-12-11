"""Inventory the exact study closure before packing. Does not modify scratch sources."""
from pathlib import Path
from collections import defaultdict,Counter
import json,os,hashlib,shutil,sys
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=Path(__file__).resolve().parents[1];S=HERE/'snapshot/rag_baselines'
GROUPS=defaultdict(set);MISSING=[]
EXCLUDE={'__pycache__','.git','.pytest_cache','.mypy_cache','.cache','node_modules'}
def add(group,p):
 p=Path(p)
 if not p.exists():MISSING.append(str(p));return
 if p.is_file():
  if p.suffix in ['.pyc','.pyo'] or p.name.endswith('.lock') or p.name in ['.env']:return
  GROUPS[group].add(str(p.relative_to(ROOT)));return
 for parent,dirs,files in os.walk(p,followlinks=False):
  dirs[:]=[d for d in dirs if d not in EXCLUDE and not d.startswith(('full_', 'job_', 'runtime_'))]
  for n in files:
   if n.endswith(('.lock','.pyc','.pyo')) or (n=='testing_utils.py' and '/transformers' in str(parent)):continue
   f=Path(parent)/n
   if f.is_file():add(group,f)
def readable(p):
 if not p.is_file() or p.suffix.lower() not in ['.py','.sh','.sbatch','.json','.yaml','.yml','.toml','.md','.txt','.csv','.jinja','.def']:return
 if p.stat().st_size>2*2**20:return
 dest=S/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
# Keep every experiment's top-level protocol/status/result, not just successful runs.
for exp in sorted((ROOT/'experiments').iterdir()):
 if not exp.is_dir():continue
 for p in exp.iterdir():
  if p.suffix.lower() in ['.json','.jsonl','.csv','.md','.txt','.yaml','.yml','.py','.sh','.sbatch'] and p.is_file():
   add('experiment-metadata',p);readable(p)
 if (exp/'frontier').exists():
  for p in (exp/'frontier').rglob('*'):readable(p)
for p in ROOT.iterdir():readable(p)
# Exact tables and analysis inputs already copied with manuscript; retain original backup history separately.
add('paper-history',ROOT/'papers/draft_refine_acl_20261030/backups')
print('Root metadata copied',flush=True)
for n in ['b83_qwen35_2b_live_router','b85_b82_qwen3_qwen35_comparison','b102_full_visdombench_2271','b109_visdom_b47_generic_2271','b121_b116_component_matrix','b132_gemma_solver_diagnosis','b134_visdom_parser_fix','b135_training_policy_pilot',
 'b288_full_reference_controls','b292_trained_source_critic','b293_late_source_comparison','b297_expert_readout_repair','b298_expanded_source_calibration','b300_extractable_source_labels','b302_consistent_source_repair','b304_bounded_portfolio','b309_all_expert_source_critic','b311_all_expert_role_readouts','b312_all_expert_difference_ranker','b313_all_expert_adequacy_exit','b317_shared_adaptive_serving','b319_lazy_search_serving','b323_drvt_completion','b324_clean_global_options','b327_full_information_policy','b328_compiled_source_policy','b329_split_vllm_critic','b330_scope_deployment','b331_matched_baselines','b332_question_pool','b333_g2_reader','b334_bge7','b336_qwen35_4b_baselines','b337_g2_qwen3vl32b','b338_g2_author_qwen3vl32b','b339_complete_model_suite','b340_global_content_graph','b341_global_qwen3_2b','b342_global_qwen35_2b','b343_global_gemma4_e4b','b346_matched_warm_timing','b347_visual_text_confirmation','b348_selected_draft_refinement','b349_updated_refine_suite','b354_gemma_original_plus_visual','b355_joint_draft_baseline','b356_gemma_adaptive_refine','b357_original_matched','b358_global_qwen35_4b','b359_gemma_original_reproduction','b360_answer_transition_audit','b361_matched_all_method_timing']:
 print('Inventory',n,flush=True)
 exp=ROOT/'experiments'/n
 if not exp.exists():continue
 # Never recursively ingest job-local model/kernel caches or duplicate public base models.
 for child in ['full','fixed','benchmark','timing','warm','partial','records','evaluation','teacher','benchmark_teacher','development_teacher','dev','features','inputs','data','corpus','forecaster','frozen','policies','target_cost','target_cost_replication','training','direct_head_diagnosis','frontier','code_before_work_stealing']:
  p=exp/child
  if p.exists():add('selected-experiments',p)
 # Logs of incomplete matched timing are scientific provenance, not a successful timing result.
 if n=='b361_matched_all_method_timing' and (exp/'logs').exists():add('incomplete-timing-logs',exp/'logs')
print('Selected experiment inventory complete',flush=True)
# The final trained role adapters and the direct-reader tuning curriculum/adapters.
add('learned-weights',ROOT/'experiments/b82_modular_agent/adapters')
packet=ROOT/'training_packets/qwen35_b40_b47_replication_20261022'
for child in ['data','assets','scripts','provenance','slurm']:
 if (packet/child).exists():add('training-packet',packet/child)
for p in packet.iterdir():
 if p.is_file():add('training-packet',p)
opt=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022'
for child in ['scripts','frontier']:
 if (opt/child).exists():add('training-packet',opt/child)
for p in opt.iterdir():
 if p.is_file():add('training-packet',p)
for p in (opt/'outputs/delta16_base').glob('*/adapter/final'):add('learned-weights',p)
for p in (packet/'outputs_frontier8_bf16').glob('*/adapter/final'):add('learned-weights',p)
add('learned-weights',ROOT/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020/adapters')
for model in ['b40','b47']:
 p=ROOT/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy'/model
 if p.exists():
  for f in p.iterdir():
   if f.is_file() and f.suffix!='.safetensors':add('training-packet',f)
print('Training packet inventory complete',flush=True)
# Dependency overlays that are not recoverable from a plain package-version list.
for p in ['experiments/b333_g2_reader/runtime','experiments/b329_split_vllm_critic/deps/gemma_vllm_overlay','training_packets/qwen35_b40_b47_replication_20261022/env/site-packages']:
 if (ROOT/p).exists():add('environment-overlays',ROOT/p)
print('Environment overlays inventory complete',flush=True)
# Fixed current retrieval representations and original CSV pools.
for p in ['experiments/b334_bge7/embeddings','experiments/b109_visdom_b47_generic_2271/retrieval','runtime/current_bm25','benchmarks/VisDoM_official']:
 path=ROOT/p
 if p.startswith('benchmarks'):
  for f in path.rglob('*'):
   if f.is_file() and f.suffix in ['.csv','.py','.md','.json'] and '.git' not in f.parts and 'docs' not in f.parts:add('retrieval-and-benchmark',f)
 else:add('retrieval-and-benchmark',path)
# Raw benchmark PDFs and parser JSON allow regeneration, not just replay.
for p in (ROOT/'benchmarks/VisDoM_official').glob('*/docs/*'):
 if p.is_file():add('source-documents',p)
for parent,dirs,files in os.walk(ROOT/'experiments/b333_g2_reader/parsed'):
 dirs[:]=[d for d in dirs if d not in EXCLUDE]
 for n in files:
  if n.endswith('.json'):add('document-parses',Path(parent)/n)
# Five model-specific frozen corpus graphs; these are the main G2 results.
graphs=['b340_global_content_graph','b341_global_qwen3_2b','b342_global_qwen35_2b','b343_global_gemma4_e4b','b358_global_qwen35_4b']
for name in graphs:add('graph-'+name,ROOT/'experiments'/name/'graph/3')
# The same underlying graph-image paths are shared by all five snapshots.
nodes=json.load(open(ROOT/'experiments/b340_global_content_graph/graph/3/nodes.json'))
for n in nodes:
 if n['visual']:add('graph-and-evaluation-images',n['content'])
del nodes
# Page images from the measured benchmark and development contexts, without entire unused render caches.
refs=[ROOT/'experiments/b339_complete_model_suite/DEVELOPMENT_INPUTS.jsonl',ROOT/'experiments/b339_complete_model_suite/INPUTS.jsonl',ROOT/'experiments/b324_clean_global_options/INPUTS.jsonl']
refs+=list((ROOT/'experiments/b309_all_expert_source_critic/inputs').glob('*.jsonl'))
def paths(v):
 if isinstance(v,dict):
  for k,x in v.items():
   if isinstance(x,str) and x.startswith(str(ROOT)) and x.lower().endswith(('.png','.jpg','.jpeg','.webp','.pdf')):add('graph-and-evaluation-images',x)
   elif isinstance(x,(dict,list)):paths(x)
 elif isinstance(v,list):
  for x in v:paths(x)
for f in refs:
 if f.exists():
  for line in f.open():
   if line.strip():paths(json.loads(line))
# Learn the frozen checkpoint dependency closure directly from deployed configs.
for folder in ['experiments/b328_compiled_source_policy/frozen','experiments/b339_complete_model_suite/frozen','experiments/b354_gemma_original_plus_visual/frozen','experiments/b357_original_matched/frozen','experiments/b359_gemma_original_reproduction/frozen']:
 for p in (ROOT/folder).glob('*.json'):
  data=json.load(open(p))
  for k,v in data.items():
   if not isinstance(v,str) or not v.startswith(str(ROOT)):continue
   q=Path(v)
   if k in ['adapter','absolute_head','ranking_head'] and q.exists():add('learned-weights',q)
print('Graph/image inventory complete',flush=True)
# Deduplicate each path across groups; raw files are stored once.
seen=set();groups={};stats={}
for group in sorted(GROUPS):
 files=sorted(GROUPS[group]-seen);seen.update(files)
 if not files:continue
 groups[group]=files;stats[group]=dict(files=len(files),bytes=sum((ROOT/f).stat().st_size for f in files))
(HERE/'manifests/inventory.json').write_text(json.dumps(dict(source_root=str(ROOT),groups=groups,statistics=stats,missing_paths=sorted(set(MISSING))),indent=2)+'\n')
print(json.dumps(dict(total_files=len(seen),total_GiB=sum(v['bytes'] for v in stats.values())/2**30,groups=stats,missing_paths=len(set(MISSING))),indent=2),flush=True)
