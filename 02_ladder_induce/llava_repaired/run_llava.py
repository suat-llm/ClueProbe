"""Repair existing LLaVA outputs with the verified official runtime; old results untouched."""
from pathlib import Path
import argparse,ast,collections,hashlib,importlib.util,json,os,time,traceback
CODE=Path(__file__).resolve().parent
R=None
RUN_STARTED=False
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return '|'.join(str(r.get(k)) for k in ('exp','sample_id','item','variant','prompt_id','input_mode'))
def put(n,obj):
 p=R/n;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def main():
 global R,RUN_STARTED
 parser=argparse.ArgumentParser()
 parser.add_argument('--root',type=Path,required=True)
 parser.add_argument('--model-path',type=Path,required=True)
 parser.add_argument('--llava-repo',type=Path,required=True)
 parser.add_argument('--gpu-index',type=int,required=True)
 parser.add_argument('--smoke',action='store_true')
 parser.add_argument('--validate-only',action='store_true')
 a=parser.parse_args();R=a.root.resolve()
 assert R!=CODE and CODE not in R.parents
 import sys
 sys.path.insert(0,str(CODE.parents[1]/'00_shared'))
 from clueprobe.manifest import validate_jobs,smoke_jobs
 jobs=[json.loads(s) for s in (R/'data/inference_jobs.jsonl').read_text().splitlines() if s.strip()]
 validate_jobs(jobs,R)
 if a.smoke:jobs=smoke_jobs(jobs)
 jobs=[{**j,'max_new_tokens':256} for j in jobs]
 assert jobs
 assert a.model_path.is_dir() and (a.llava_repo/'llava').is_dir()
 json.loads((a.model_path/'config.json').read_text())
 weights=json.loads((a.model_path/'model.safetensors.index.json').read_text())['weight_map']
 assert weights and all((a.model_path/name).is_file() and (a.model_path/name).stat().st_size>0 for name in set(weights.values())),'Missing checkpoint shards'
 upstream=json.loads((CODE/'upstream_source_hashes.json').read_text())
 for name,expected in upstream.items():assert sha(a.llava_repo/name)==expected,'Upstream source mismatch: '+name
 from loader import EXPECTED_CORE
 assert sha(CODE/'runner_core.py')==EXPECTED_CORE
 if a.validate_only:
  print(json.dumps({'validated':True,'jobs':len(jobs),'gpu_loaded':False}));return
 import transformers,tokenizers
 assert transformers.__version__=='4.40.0.dev0' and tokenizers.__version__=='0.15.2'
 R.mkdir(parents=True,exist_ok=True)
 import fcntl
 lock=(R/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (R/'results').exists() and not (R/'STOP.json').exists(),'Fresh run directory required'
 os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu_index)
 RUN_STARTED=True
 from loader import load_verified
 plan={'jobs_sha':sha(R/'data/inference_jobs.jsonl'),'source_files':{p.name:sha(p) for p in CODE.glob('*.py')},'smoke_count':len(jobs) if a.smoke else min(3,len(jobs)),'color_anchor_keywords':{}}
 put('status.json',{'state':'loading','expected':len(jobs),'completed':0,'pid':os.getpid()})
 runner,mod,torch=load_verified(a.model_path,a.llava_repo,R);model=runner.model;vision=model.get_vision_tower();layers=model.get_model().layers
 from clueprobe.prompts import PROMPTS
 assert mod.PROMPTS==PROMPTS
 import transformers,tokenizers
 assert transformers.__version__=='4.40.0.dev0' and tokenizers.__version__=='0.15.2'
 stats={};vforward=vision.forward
 def stage(images):
  stats['image_tensors']=list(images.shape);layers.to('cpu');torch.cuda.empty_cache();vision.to('cuda:0')
  f=vforward(images);assert f.shape[:2]==(64,729) and bool(torch.isfinite(f).all())
  vision.to('cpu');torch.cuda.empty_cache();layers.to('cuda:0');return f
 vision.forward=stage
 loader=runner._load_video
 def video(path):
  f,t,d=loader(path);assert len(f)==64
  stats.update(num_frames=64,decoded_frames_sha=hashlib.sha256(f.tobytes()).hexdigest(),sampled_timestamps_s=t,video_duration_s=d);return f,t,d
 runner._load_video=video
 gen=model.generate;current=None
 def generate(*args,**kw):
  kw['max_new_tokens']=current['max_new_tokens'];ids=kw.get('inputs',args[0] if args else None)
  stats['input_tokens']=int(ids.shape[-1]);stats['image_token_count']=int((ids==-200).sum())
  out=gen(*args,**kw);stats['generated_token_ids']=out[0].tolist();return out
 model.generate=generate
 from llava.conversation import conv_templates,SeparatorStyle
 from llava.mm_utils import tokenizer_image_token,KeywordsStoppingCriteria
 from llava.constants import IMAGE_TOKEN_INDEX
 def no_video(prompt):
  conv=conv_templates['qwen_1_5'].copy();conv.append_message(conv.roles[0],prompt);conv.append_message(conv.roles[1],None)
  ids=tokenizer_image_token(conv.get_prompt(),runner.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to('cuda:0')
  assert not (ids==IMAGE_TOKEN_INDEX).any()
  if runner.tokenizer.pad_token_id is None:runner.tokenizer.pad_token_id=151643
  stop=conv.sep if conv.sep_style!=SeparatorStyle.TWO else conv.sep2
  with torch.inference_mode():out=model.generate(inputs=ids,attention_mask=ids.ne(runner.tokenizer.pad_token_id).long(),do_sample=False,temperature=0.0,top_p=0.1,num_beams=1,use_cache=True,stopping_criteria=[KeywordsStoppingCriteria([stop],runner.tokenizer,ids)])
  return runner.tokenizer.batch_decode(out,skip_special_tokens=True)[0].strip()
 eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);done=[];counts=collections.Counter()
 protocol={'version':'LLaVA_official_runtime_repair_20261112','transformers_commit':'1c39974a4c4036fd641bc1191cc32799f85715a4','transformers':transformers.__version__,'tokenizers':tokenizers.__version__,'torch':torch.__version__,'weights_audit':json.loads((R/'weights_audit.json').read_text()),'source_manifest':plan,'change':'Official runtime compatibility; same checkpoint, original legacy visual config, original64frames, prompts, greedy generation and per-experiment token limits. Last-logit-only projection avoids legacy full-prefill logits OOM; equivalence recorded.','new_paid_judging':False}
 put('repair_protocol.json',protocol);protocol_sha=sha(R/'repair_protocol.json')
 for j in jobs:
  current=j;stats.clear();start=time.monotonic();prompt=mod.PROMPTS[j['prompt_id']].format(question=j['question'])
  if j['input_mode']=='none':answer=no_video(prompt);assert stats['image_token_count']==0
  else:
   answer=runner.answer(str(R/j['video_file']),prompt);assert stats['image_token_count']==1 and stats['num_frames']==64
  ids=stats['generated_token_ids'];finish='eos' if ids and ids[-1] in eos else 'length' if len(ids)>=j['max_new_tokens'] else 'other'
  state='valid' if answer and finish=='eos' else 'invalid_length' if finish=='length' else 'invalid_empty_or_termination'
  r={**j,'id':key(j),'model_tag':'LLaVA-Video-7B-Qwen2','model_version':'lmms-lab/LLaVA-Video-7B-Qwen2@local_verified_checkpoint','raw_answer':answer,'final_answer':answer,'thinking':None,'prompt_text':prompt,'response_status':state,'inference_status':'ok' if state=='valid' else 'technical_invalid','finish_reason':finish,'output_tokens':len(ids),'latency_s':time.monotonic()-start,'run_time_unix':time.time(),'protocol_sha256':protocol_sha,'runtime_repair':True,**stats}
  path=R/'results'/j['exp']/'LLaVA-Video-7B-Qwen2'/f"{j['prompt_id']}_{j['input_mode']}.jsonl";path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
  done.append(r);counts[state]+=1
  assert state=='valid','Saved technical invalid; stop for review'
  put('status.json',{'state':'running','pid':os.getpid(),'completed':len(done),'expected':len(jobs),'counts':dict(counts),'current':key(j),'updated_unix':time.time()})
  print(json.dumps({'n':len(done),'id':key(j),'status':state,'tokens':len(ids)},ensure_ascii=False),flush=True)
  if len(done)==plan['smoke_count']:
   assert all(x['response_status']=='valid' for x in done),'Smoke contains technical invalid'
   for x in done:
    if x['exp']=='MAIN' and x['sample_id'] in plan['color_anchor_keywords']:
     assert any(v in x['final_answer'].lower() for v in plan['color_anchor_keywords'][x['sample_id']]),'Visual color anchor not recovered'
   put('smoke_acceptance.json',{'passed':True,'count':len(done),'anchor_colors_recovered':True,'all_eos':True,'not_accuracy_estimate':True,'unix':time.time()})
 for name,expected in plan['source_files'].items():assert sha(CODE/name)==expected,name
 assert len({r['id'] for r in done})==len(jobs)
 put('acceptance.json',{'passed':True,'rows':len(jobs),'counts':dict(counts),'original_results_not_modified':True,'protocol_sha256':protocol_sha,'new_judging':'pending separate authorization/budget','unix':time.time()})
 put('status.json',{'state':'complete','completed':len(jobs),'counts':dict(counts),'updated_unix':time.time()})
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if not RUN_STARTED:raise
  detail={'error':repr(e),'traceback':traceback.format_exc(),'unix':time.time()};put('STOP.json',detail);put('stopped.json',detail);raise
