"""Explicit single-GPU launcher for verified J1 training and J1/J5/J6 evaluation."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from deploy import CODE,read,lines,sha,safe_file,verify_frozen,model_manifest

def preflight(a):
 root=a.root.resolve();verify_frozen(root,a.profile)
 if a.gpu_index<0:raise ValueError('Assigned GPU index must be nonnegative')
 if a.profile=='j1-train':
  if a.training_videos is None:raise ValueError('--training-videos is required')
  ready=read(root/'weights_ready.json')
  for n,h in ready['weight_sha256'].items():
   if sha(safe_file(a.model_path,n))!=h:raise ValueError('Frozen J1 checkpoint changed')
  for item in read(root/'training_media.json')['media']:
   if sha(safe_file(a.training_videos,item['video_id']+'.mp4'))!=item['sha256']:raise ValueError('Training media changed')
  tr=lines(root/f'data/{a.group}_train.jsonl');dev=lines(root/f'data/{a.group}_dev.jsonl')
  if len(tr)!=546 or len(dev)!=62 or len({r['sample_id'] for r in tr+dev})!=608:raise ValueError('Frozen608 split counts changed')
  if {r['video_id'] for r in tr}&{r['video_id'] for r in dev}:raise ValueError('Training/development videos overlap')
  for r in tr+dev:safe_file(a.training_videos,r['video_filename'])
  target=root/'training'/a.group
 else:
  if a.media_root is None or a.model_manifest is None:raise ValueError('--media-root and --model-manifest are required for evaluation')
  model_manifest(a.model_path,a.model_manifest)
  rows=lines(root/'main_inputs.jsonl');cfg=read(root/'config.json')
  if len(rows)!=1721 or len({r['sample_id'] for r in rows})!=1721 or any(set(r)!={'sample_id','video_id','question_zh','video_relative_path'} for r in rows):raise ValueError('Canonical MAIN input changed')
  if len(cfg['smoke_ids'])!=3 or len(set(cfg['smoke_ids']))!=3 or not set(cfg['smoke_ids'])<={r['sample_id'] for r in rows}:raise ValueError('Smoke IDs changed')
  for r in rows:safe_file(a.media_root,r['video_relative_path'])
  for m in read(root/'main_media.json'):
   f=safe_file(a.media_root,m['relative_path'])
   if f.stat().st_size!=m['bytes'] or sha(f)!=m['sha256']:raise ValueError('Evaluation video changed')
  trained=a.profile in ('j1-binary','j1-ternary','j5')
  if trained:
   if a.adapter_path is None or not a.adapter_sha256 or not a.adapter_config_sha256:raise ValueError('Frozen adapter path and expected weight/config SHA are required')
   if sha(a.adapter_path/'adapter_model.safetensors')!=a.adapter_sha256 or sha(a.adapter_path/'adapter_config.json')!=a.adapter_config_sha256:raise ValueError('Adapter differs from confirmed training artifacts')
  elif a.adapter_path is not None:raise ValueError('Base/few-shot conditions must not load an adapter')
  target=root
 if (target/'started.json').exists() or (target/'completion.json').exists():raise FileExistsError('Existing run; recovery requires separate diagnosis')
 return target

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--profile',choices=['j1-train','j1-base','j1-binary','j1-ternary','j5','j6'],required=True)
 p.add_argument('--root',type=Path,required=True);p.add_argument('--model-path',type=Path,required=True);p.add_argument('--gpu-index',type=int,required=True)
 p.add_argument('--group',choices=['binary','ternary'],default='ternary');p.add_argument('--training-videos',type=Path);p.add_argument('--media-root',type=Path);p.add_argument('--model-manifest',type=Path)
 p.add_argument('--adapter-path',type=Path);p.add_argument('--adapter-sha256');p.add_argument('--adapter-config-sha256');p.add_argument('--execute',action='store_true')
 a=p.parse_args()
 if a.root.resolve()==CODE or CODE in a.root.resolve().parents:raise ValueError('Use an external writable run root')
 preflight(a)
 if not a.execute:print('Frozen inputs, model/media and condition checked. No worker, GPU or API started.');return
 payload={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(a).items() if k!='execute'}
 receipt={'deployment':payload,'original_freeze_sha256':sha(a.root/'freeze.json'),'code':{f.name:sha(f) for f in CODE.glob('*.py')}}
 protocol=a.root/'portable_protocol.json'
 if protocol.exists() and read(protocol)!=receipt:raise ValueError('Portable run protocol changed')
 protocol.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 env=dict(os.environ,CLUEPROBE_SUPP_EXECUTION='1',CLUEPROBE_SUPP_ROOT=str(a.root.resolve()),CLUEPROBE_SUPP_MODEL=str(a.model_path.resolve()),CLUEPROBE_SUPP_GPU=str(a.gpu_index),CLUEPROBE_SUPP_PROFILE=a.profile,CUDA_VISIBLE_DEVICES=str(a.gpu_index),TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
 if a.training_videos:env['CLUEPROBE_SUPP_TRAIN_VIDEOS']=str(a.training_videos.resolve())
 if a.media_root:env['CLUEPROBE_SUPP_MEDIA']=str(a.media_root.resolve())
 if a.adapter_path:env['CLUEPROBE_SUPP_ADAPTER']=str(a.adapter_path.resolve())
 else:env.pop('CLUEPROBE_SUPP_ADAPTER',None)
 if a.profile=='j1-train':args=['train_j1.py','--group',a.group]
 else:args=['eval_j1.py' if a.profile.startswith('j1-') else 'eval_'+a.profile+'.py']
 raise SystemExit(subprocess.call([sys.executable,str(CODE/args[0]),*args[1:]],env=env))
if __name__=='__main__':main()
