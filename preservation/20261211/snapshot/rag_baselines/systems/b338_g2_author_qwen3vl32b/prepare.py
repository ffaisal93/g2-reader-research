"""Author-code experiment configuration; the upstream working tree stays clean."""
from pathlib import Path
import json,hashlib,csv,ast,subprocess
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b338_g2_author_qwen3vl32b';SOURCE=ROOT/'experiments/b337_g2_qwen3vl32b'
DATASETS={'paper_tab':('paper_tab','paper_tab/paper_tab.csv'),'feta_tab':('feta_tab','feta_tab/feta_tab.csv'),'spiqa':('spiqa','spiqa/spiqa.csv'),'scigraphqa':('scgqa','scigraphvqa/scigraphqa.csv'),'slidevqa':('slidevqa','slidevqa/slidevqa.csv')}
def main():
 for d in ['frontier','runtime','smoke','full/q3vl_32b_author','teacher/primary','memories','graph_ready','graph_locks','qa_locks','author_traces','pdf_tmp','question_csv']:(HERE/d).mkdir(parents=True,exist_ok=True)
 rows=[json.loads(l) for l in (SOURCE/'INPUTS.jsonl').read_text().splitlines()];native={};paths={};pools={};used=set()
 for d,(key,relative) in DATASETS.items():
  csvpath=ROOT/'benchmarks/VisDoM_official'/relative
  with csvpath.open() as f:rawrows=list(csv.DictReader(f))
  native[d]={r['q_id'] if r['q_id'].startswith(('scgqa_',d+'_')) else d+'_'+r['q_id']:r for r in rawrows}
  localcsv=HERE/'question_csv'/(key+'.csv')
  with localcsv.open('w') as f:
   w=csv.DictWriter(f,fieldnames=['q_id','documents']);w.writeheader();w.writerows(dict(q_id=uid,documents=r['documents']) for uid,r in native[d].items())
  paths[key]=dict(csv=str(localcsv),mineru_dir=str(HERE/'mineru'/key),key='q_id',docs_col='documents')
 for r in rows:
  raw=native[r['dataset']][r['id']];assert raw['question'].strip()==r['question'].strip(),r['id']
  docs=[Path(d).stem for d in ast.literal_eval(raw['documents'])[:5]];pools[r['id']]=dict(dataset=r['dataset'],author_config_key=DATASETS[r['dataset']][0],documents=docs)
  used.update((r['dataset'],doc) for doc in docs)
 for dataset,doc in sorted(used):
  manifest=json.loads((SOURCE/'parsed_manifests'/dataset/(doc+'.json')).read_text());listing=next(SOURCE/'parsed'/r['path'] for r in manifest['files'] if r['path'].endswith('_content_list.json'))
  # Match the original resolver's two directory descents, preserving all parsed files.
  dest=HERE/'mineru'/DATASETS[dataset][0]/doc/'mineru';dest.mkdir(parents=True,exist_ok=True)
  leaf=dest/'document'
  if not leaf.exists():leaf.symlink_to(listing.parent.resolve(),target_is_directory=True)
 (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(HERE/'DATASET_PATHS.json').write_text(json.dumps(paths,indent=2)+'\n');(HERE/'AUTHOR_POOLS.json').write_text(json.dumps(pools,indent=2)+'\n')
 smoke=[json.loads(l) for l in (SOURCE/'SMOKE_INPUTS.jsonl').read_text().splitlines()];(HERE/'SMOKE_INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in smoke))
 protocol=dict(name='Unmodified author-code inference with explicitly shared local evaluation choices',model='Qwen/Qwen3-VL-32B-Instruct',model_path=str(ROOT.parent/'models/Qwen-Qwen3-VL-32B-Instruct'),revision=json.loads((SOURCE/'RUN_PROTOCOL.json').read_text())['revision'],upstream_commit=subprocess.check_output(['git','-C',str(HERE/'upstream'),'rev-parse','HEAD'],text=True).strip(),core_algorithm_source_modified=False,questions=2271,question_source='Same B333/B337 IDs and questions, verified against source CSVs.',question_sha256=hashlib.sha256((HERE/'INPUTS.jsonl').read_bytes()).hexdigest(),document_pool='Unmodified author resolver: first five documents in native CSV order. This differs from adapted run full question pool.',embedding='User-selected local BGE-base-en-v1.5 served through OpenAI-compatible embeddings API; FP32 normalized CLS, max512, no added query instruction because the unmodified author API provides none.',judge='User-selected local Qwen3.5-27B with our existing anonymous three-label rubric.',explicit_user_overrides=['Same 2271 questions','Local BGE encoder','Local Qwen3.5-27B judge'],exact_paper_score_reproduction=False,native_graph_build='Original construct_memory(qid,evolve_iters=3,window_size=3). Preserve native load/default behavior and caught evolution TypeError.',native_online='Original DAGPred.get_pred_dag; no overrides to prompts, query_llm, DAG validation, keyword retrieval, trajectory handling, decoding or max_adjust_rounds.',online_repetitions=1,output_denominator='2271 questions, one first measured answer per question; errors retained as empty scored answers by outer orchestration.',tensor_parallel_size=2,replicas_per_node=4,gpus_per_job=8,global_gpu_job_limit=25,method_cache_reuse=False)
 (HERE/'RUN_PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n');print('Prepared:',len(rows),'shared questions;',len(used),'source documents for native first-five pools.')
if __name__=='__main__':main()
