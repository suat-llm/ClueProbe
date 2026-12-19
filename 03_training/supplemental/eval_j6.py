"""One new, immutable inference condition; no paid judge and no retries."""
from pathlib import Path
import os,json,time,hashlib,fcntl,subprocess,traceback,datetime,gc
R=Path(os.environ['CLUEPROBE_SUPP_ROOT'])
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(name,v):
 p=R/name;t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2));os.replace(t,p)
def append(p,v):
 with p.open('a') as f:f.write(json.dumps(v,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
lock=(R/'job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (R/'started.json').exists(),'Already started; inspect instead of restarting'
C=read(R/'config.json');C['model_path']=os.environ['CLUEPROBE_SUPP_MODEL'];C['media_root']=os.environ['CLUEPROBE_SUPP_MEDIA'];C['adapter_path']=os.environ.get('CLUEPROBE_SUPP_ADAPTER') or None;put('started.json',{'pid':os.getpid(),'utc':now()})
def status(s,**kw):put('status.json',{'state':s,'utc':now(),'pid':os.getpid(),**kw})
try:
 from deploy import verify_frozen
 verify_frozen(R,os.environ['CLUEPROBE_SUPP_PROFILE'])
 data=rows(R/'main_inputs.jsonl');assert len(data)==len({r['sample_id'] for r in data})==1721
 assert all(set(r)=={'sample_id','video_id','question_zh','video_relative_path'} for r in data)
 media=Path(C['media_root']);assert all((media/r['video_relative_path']).is_file() for r in data)
 for x in read(R/'main_media.json'):
  p=media/x['relative_path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],str(p)
 put('media_acceptance.json',{'passed':True,'files':len(read(R/'main_media.json'))})
 gpu=None
 def inventory():
  text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  return [dict(zip(('index','uuid','free','util'),[int(v[0]),v[1],int(v[2]),int(v[3])])) for l in text.splitlines() if (v:=[s.strip() for s in l.split(',')])]
 while gpu is None:
  for g in inventory():
   if g['index']!=int(os.environ['CLUEPROBE_SUPP_GPU']):continue
   if g['free']<C.get('minimum_free_mib',23000) or g['util']>3:continue
   f=(Path.home()/f".clueprobe_gpu_{g['index']}.lock").open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   time.sleep(10);after={x['index']:x for x in inventory()}[g['index']]
   if after['free']>=C.get('minimum_free_mib',23000) and after['util']<=3:gpu=g;gpu_lock=f;break
   f.close()
  if gpu is None:status('waiting_for_gpu');time.sleep(30)
 os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid'];status('loading_model',gpu=gpu)
 import torch,transformers,peft
 from transformers import AutoProcessor,AutoModelForImageTextToText,set_seed
 torch.set_num_threads(2);set_seed(20261102)
 processor=AutoProcessor.from_pretrained(C['model_path'],local_files_only=True,trust_remote_code=True)
 model=AutoModelForImageTextToText.from_pretrained(C['model_path'],local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0')
 if C.get('adapter_path'):
  from peft import PeftModel
  model=PeftModel.from_pretrained(model,C['adapter_path'],is_trainable=False)
 model.eval();model.config.use_cache=True
 processor.save_pretrained(R/'processor_snapshot')
 put('environment.json',{'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'gpu':gpu,'config':C})
 eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
 # The existing MAIN smoke IDs cover A/G/U; use each once in the final data.
 smoke_ids=C['smoke_ids'];order=[next(r for r in data if r['sample_id']==i) for i in smoke_ids]+[r for r in data if r['sample_id'] not in smoke_ids]
 records=[]
 for r in order:
  status('generating',completed=len(records),expected=1721,sample_id=r['sample_id'],gpu=gpu)
  t=time.perf_counter();video=str(media/r['video_relative_path']);prompt=C['prompt_template'].replace('{question}',r['question_zh'])
  msg=[{'role':'user','content':[{'type':'video','video':video},{'type':'text','text':prompt}]}]
  text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
  inp=processor(text=[text],videos=[video],return_tensors='pt',cap_pixels_per_frame=True,return_metadata=True)
  md=inp.pop('video_metadata')[0];frames=[int(i) for i in (md['frames_indices'] if isinstance(md,dict) else md.frames_indices)]
  n=int(inp['input_ids'].shape[-1]);grid=inp['video_grid_thw'].tolist();assert frames and grid
  inp={k:v.to('cuda:0') for k,v in inp.items()}
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):gen=model.generate(**inp,max_new_tokens=128,do_sample=False,num_beams=1,use_cache=True)
  tail=gen[0,n:].tolist();answer=processor.tokenizer.decode(tail,skip_special_tokens=True);torch.cuda.synchronize()
  finish='eos' if tail and tail[-1] in eos else 'length' if len(tail)>=128 else 'other'
  valid=bool(answer.strip()) and finish=='eos'
  rec=dict(r,condition=C['condition'],prompt_id='P1',prompt_text=prompt,raw_answer=answer,final_answer=answer,finish_reason=finish,response_status='valid' if valid else 'truncated' if finish=='length' else 'invalid',inference_status='ok' if valid else 'technical_invalid',output_tokens=len(tail),generated_token_ids=tail,input_tokens=n,video_grid_thw=grid,sampled_frame_indices=frames,elapsed_seconds=time.perf_counter()-t,utc=now())
  append(R/'raw_predictions.jsonl',rec);records.append(rec)
  del inp,gen;gc.collect()
  if len(records)==3:
   assert all(x['inference_status']=='ok' for x in records),'Smoke has abnormal output'
   put('smoke_ready.json',{'rows':3,'ids':smoke_ids,'raw_sha256':sha(R/'raw_predictions.jsonl')})
   status('waiting_smoke_review',completed=3,gpu=gpu)
   deadline=time.monotonic()+1800
   while not (R/'smoke_approved.json').exists():
    assert time.monotonic()<deadline,'Smoke review timeout';time.sleep(3)
   assert read(R/'smoke_approved.json')['raw_sha256']==sha(R/'raw_predictions.jsonl')
 assert len(records)==len({x['sample_id'] for x in records})==1721
 put('completion.json',{'rows':1721,'valid':sum(x['inference_status']=='ok' for x in records),'technical_invalid':sum(x['inference_status']!='ok' for x in records),'raw_sha256':sha(R/'raw_predictions.jsonl'),'utc':now(),'DS_status':'not_yet_judged'})
 status('generation_complete',completed=1721)
except BaseException as e:
 put('STOP.json',{'utc':now(),'error':repr(e),'traceback':traceback.format_exc(),'no_auto_retry':True});status('stopped',error=repr(e));raise
