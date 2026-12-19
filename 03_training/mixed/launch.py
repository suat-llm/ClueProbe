"""Portable single-host deployment of the verified mixed P0/P1 workers."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
CODE=Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def lines(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def safe_file(root,relative):
 rel=Path(relative)
 if rel.is_absolute() or '..' in rel.parts:raise ValueError('Expected safe relative path')
 path=Path(root)/rel
 if not path.is_file():raise FileNotFoundError(path)
 return path

def preflight(a):
 root=a.root.resolve();cfg=read(root/'config.json')
 if a.mode=='train' and len(a.gpus)!=2:raise ValueError('Original mixed training requires exactly two assigned GPUs')
 if a.mode=='eval' and len(a.gpus)!=(2 if a.kind=='mme' else 1):raise ValueError('Evaluation requires one GPU, or two for MME')
 if len(a.gpus)!=len(set(a.gpus)) or min(a.gpus)<0:raise ValueError('GPU indices must be nonnegative and unique')
 if a.resume137 and (a.mode!='train' or a.condition!='ternary'):raise ValueError('checkpoint137 resume applies only to ternary training')
 if a.mode=='eval' and a.kind in ('induce','mme') and a.condition!='ternary':raise ValueError('Original mixed INDUCE/MME condition is ternary only')
 expected_cfg=read(CODE.parents[1]/'configs/mixed_p0p1.json')
 for key in ('base_model','seed','r','lora_alpha','learning_rate','epochs','dtype','micro_batch_size','gradient_accumulation_steps','lora_dropout','optimizer','weight_decay','gradient_clip','loss_implementation','AMP_bfloat16','prompts'):
  if cfg.get(key)!=expected_cfg.get(key):raise ValueError('Scientific configuration changed: '+key)
 expected_data=read(CODE/'frozen_data_hashes.json')
 for name,h in expected_data.items():
  f=root/name
  if f.is_file() and sha(f)!=h:raise ValueError('Canonical data changed: '+name)
 for n,v in read(root/'data/model_hashes.json').items():
  if sha(safe_file(a.model_path,n))!=v['sha256']:raise ValueError('Checkpoint mismatch: '+n)
 if a.mode=='train':
  if a.train_videos is None:raise ValueError('--train-videos is required')
  for item in read(root/'data/train_media.json')['files']:
   if sha(safe_file(a.train_videos,item['video_id']+'.mp4'))!=item['sha256']:raise ValueError('Training video changed')
  tr=lines(root/f'data/{a.condition}_train.jsonl');dev=lines(root/f'data/{a.condition}_dev.jsonl')
  if len(tr)!=1092 or len(dev)!=124:raise ValueError('Frozen mixed split counts changed')
  if len({r['sample_id'] for r in tr})!=546 or len({r['sample_id'] for r in dev})!=62:raise ValueError('Frozen base-question counts changed')
  if {r['video_id'] for r in tr}&{r['video_id'] for r in dev}:raise ValueError('Train/dev video overlap')
  if len({r['record_id'] for r in tr+dev})!=len(tr+dev):raise ValueError('Duplicate mixed record ID')
  for r in tr+dev:
   prompt=cfg['prompts']['P1_binary' if a.condition=='binary' and r['prompt_id']=='P1' else r['prompt_id']].format(question=r['question_zh'])
   if r['user_prompt']!=prompt:raise ValueError('Prompt differs from frozen condition')
   safe_file(a.train_videos,r['video_filename'])
  read(root/'data/old_cpu_lengths.json')
  if a.resume137:
   for n,v in read(root/'resume_review.json')['checkpoint'].items():
    if sha(safe_file(root/'resume/checkpoint-137',n))!=v['sha256']:raise ValueError('Resume checkpoint changed')
   safe_file(root,'resume/committed_microsteps.jsonl')
 else:
  rows=lines(root/f'data/{a.kind}_inputs.jsonl');expected={'main':1721,'induce':600,'mme':500}[a.kind]
  allowed={'sample_id','video_id','question_zh','video_relative_path'} if a.kind!='mme' else {'sample_id','video_id','question','options','media_relative_path'}
  if len(rows)!=expected or len({r['sample_id'] for r in rows})!=expected or any(set(r)!=allowed for r in rows):raise ValueError('Changed inference schema or population')
  media=getattr(a,a.kind+'_media')
  if media is None:raise ValueError('Explicit evaluation media root required')
  for r in rows:safe_file(media,r['media_relative_path'] if a.kind=='mme' else r['video_relative_path'])
  cert=read(root/f'training/{a.condition}/completion.json')
  adapter=root/f'training/{a.condition}/final_adapter'
  if not cert['passed'] or sha(adapter/'adapter_model.safetensors')!=cert['adapter_sha256'] or sha(adapter/'adapter_config.json')!=cert['adapter_config_sha256']:raise ValueError('Adapter certificate mismatch')
  if a.kind=='induce':safe_file(root,'data/induce_routing.jsonl')
  if a.kind=='mme':
   safe_file(root,'data/mme_answer_key.jsonl')
   if sha(safe_file(root,'data/mme_official_parser.py.txt'))!='5ab5d0304b61f6285d75553cdb46377f2f29cba84963bd7879cc2efa435d46c3':raise ValueError('Official MME parser changed')
 deployment={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(a).items() if k in ('root','train_videos','main_media','induce_media','mme_media','gpus','resume137')}
 deployment['model']=str(a.model_path.resolve())
 data=[p for p in (root/'data').rglob('*') if p.is_file()]
 if a.resume137:data.extend(p for p in (root/'resume').rglob('*') if p.is_file());data.append(root/'resume_review.json')
 receipt={'deployment':deployment,'code':{p.name:sha(p) for p in CODE.glob('*.py')},'inputs':{str(p.relative_to(root)):sha(p) for p in [root/'config.json',*data]}}
 return receipt

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--mode',choices=['train','eval'],required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--model-path',type=Path,required=True)
 p.add_argument('--condition',choices=['binary','ternary'],required=True);p.add_argument('--gpus',type=int,nargs='+',required=True)
 p.add_argument('--train-videos',type=Path);p.add_argument('--main-media',type=Path);p.add_argument('--induce-media',type=Path);p.add_argument('--mme-media',type=Path)
 p.add_argument('--kind',choices=['main','induce','mme'],default='main');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
 p.add_argument('--resume137',action='store_true');p.add_argument('--execute',action='store_true',help='Allow the selected GPU worker to start; default is CPU-only preflight')
 a=p.parse_args()
 if not 0<=a.shard<a.shards:raise ValueError('Invalid shard index/count')
 if a.root.resolve()==CODE or CODE in a.root.resolve().parents:raise ValueError('Run root must be outside source directory')
 receipt=preflight(a)
 if not a.execute:print('Frozen inputs, model/media hashes and routing checked. No worker or GPU started.');return
 jobid=f'{a.mode}_{a.condition}_{a.kind}_{a.shard}_{a.shards}'
 target=a.root/'training'/a.condition if a.mode=='train' else a.root/'evaluation'/jobid
 if (target/'started.json').exists() or (target/'completion.json').exists():raise FileExistsError('Existing job: explicit recovery needs a separate reviewed implementation')
 freeze=a.root/'runtime'/f'{jobid}.freeze.json';freeze.parent.mkdir(parents=True,exist_ok=True)
 if freeze.exists() and read(freeze)!=receipt:raise ValueError('Frozen source, input or deployment changed')
 freeze.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 env=dict(os.environ,CLUEPROBE_MIXED_DEPLOYMENT=json.dumps(receipt['deployment']),CLUEPROBE_MIXED_FREEZE=str(freeze.resolve()),TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
 if a.mode=='train':args=['train_worker.py','--condition',a.condition]
 else:args=['eval_worker.py','--job',json.dumps({'id':jobid,'kind':a.kind,'condition':a.condition,'shard':a.shard,'shards':a.shards,'gpus':len(a.gpus)})]
 raise SystemExit(subprocess.call([sys.executable,str(CODE/args[0]),*args[1:]],env=env))
if __name__=='__main__':main()
