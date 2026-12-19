"""Versioned paired TRAIN. Tail loss + expandable allocator, unchanged inputs.
CPU input audit, real-GPU gate, AMP check and adapter/optimizer resume precede SFT.
"""
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import pathlib,argparse,json,hashlib,time,fcntl,subprocess,shutil,gc
CODE=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--model-path',required=True);ap.add_argument('--video-dir',required=True);ap.add_argument('--group',choices=['all','binary','ternary'],default='all');ap.add_argument('--run-root',type=pathlib.Path,required=True);ap.add_argument('--evidence-root',type=pathlib.Path,required=True);ap.add_argument('--config',type=pathlib.Path,required=True);ap.add_argument('--gpu-index',type=int,required=True);ap.add_argument('--validate-only',action='store_true');a=ap.parse_args()
P=a.run_root.resolve();ROOT=a.evidence_root.resolve()
assert P!=CODE and CODE not in P.parents

config=json.loads(a.config.read_text(encoding='utf-8'))
config['allowed_gpu_indices']=[a.gpu_index]
required=[ROOT/'runtime/real_qwen_tail_validation_expandable.json',ROOT/'media_manifest_4090.json',ROOT/'supervised_tail_loss_candidate.py',P/'runtime/cpu_preprocess_all608.json',P/'data/canonical.jsonl',P/'data/ternary_train.jsonl',P/'data/ternary_dev.jsonl']
for group in (['binary','ternary'] if a.group=='all' else [a.group]):
 required.extend([P/f'data/{group}_train.jsonl',P/f'data/{group}_dev.jsonl'])
for path in required:assert path.is_file(),'Missing required evidence/input: '+str(path)
if a.validate_only:
 print('Required evidence and split files found; no preprocessing, GPU loading or training performed.');raise SystemExit(0)
P.mkdir(parents=True,exist_ok=True)
job=(P/'scheduler.lock').open('a');fcntl.flock(job,fcntl.LOCK_EX|fcntl.LOCK_NB)
(P/'runtime').mkdir(parents=True,exist_ok=True);(P/'checkpoints').mkdir(exist_ok=True)
def load(p):return [json.loads(l) for l in pathlib.Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=pathlib.Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8');tmp.replace(p)
def status(state,**kw):dump(P/'status.json',{'state':state,'time':time.time(),**kw})
try:
 evidence=ROOT/'runtime/real_qwen_tail_validation_expandable.json'
 report=json.loads(evidence.read_text())
 assert report['status']=='short_real_video_equivalence_and_long_candidate_updates_passed'
 assert len(report['short_comparisons'])==len(report['long_candidate_steps'])==3
 for r in report['short_comparisons']:
  assert abs(r['full_loss']-r['tail_loss'])<=.01 and r['relative_gradient_l2_error']<=.02
 assert config['loss_implementation']=='assistant_tail_same_objective'
 assert sha(CODE/'supervised_tail_loss_candidate.py')==sha(ROOT/'supervised_tail_loss_candidate.py')
 manifest=json.loads((ROOT/'media_manifest_4090.json').read_text())
 for r in manifest['files']:
  path=pathlib.Path(a.video_dir)/(r['video_id']+'.mp4')
  assert path.is_file() and sha(path)==r['sha256'],f'Invalid original video {path}'
 assert shutil.disk_usage(P).free>=8*1024**3,'Need8GiB free for safe checkpoints'
 # CPU-only all608 verification is done before acquiring any GPU.
 audit_path=P/'runtime/cpu_cross_server_all608_inputs.json'
 if not audit_path.exists():
  status('cpu_preprocessing_all608')
  subprocess.run([os.sys.executable,str(CODE/'cpu_cross_server_all608.py'),'--project',str(P),'--model',a.model_path,'--video-dir',a.video_dir],check=True)
 audit=json.loads(audit_path.read_text());assert audit['status']=='all608_real_inputs_same_token_counts_and_video_grids'
 assert len(audit['rows'])==len({r['sample_id'] for r in audit['rows']})==608
 assert {r['sample_id'] for r in audit['rows']}=={r['sample_id'] for r in load(P/'data/canonical.jsonl')}
 ref=json.loads((P/'runtime/cpu_preprocess_all608.json').read_text());lengths={r['sample_id']:r for r in ref['rows']}
 def idle(i):
  try:
   s=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
   free,util=map(int,s.strip().split(','));return free>=23500 and util<=3
  except (subprocess.CalledProcessError,ValueError):return False
 gl=None
 while gl is None:
  for i in config['allowed_gpu_indices']:
   candidate=(pathlib.Path.home()/f'.clueprobe_gpu_{i}.lock').open('a')
   try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:candidate.close();continue
   if idle(i):
    time.sleep(10)
    if idle(i):gl=candidate;physical_gpu=i;os.environ['CUDA_VISIBLE_DEVICES']=str(i);break
   candidate.close()
  if gl is None:status('waiting_stable_idle_gpu');time.sleep(30)
 import torch,transformers,peft
 from transformers import AutoProcessor,AutoModelForImageTextToText,TrainingArguments,set_seed
 from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
 from safetensors.torch import load_file
 from supervised_tail_loss_candidate import supervised_tail_loss
 from tail_trainer import TailTrainer,FiniteAndDiskGuard
 torch.set_num_threads(2)
 processor=AutoProcessor.from_pretrained(a.model_path,trust_remote_code=True)
 processor.save_pretrained(P/'runtime/processor_snapshot')
 dump(P/'runtime/environment.json',{'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'gpu_index':physical_gpu,'gpu_name':torch.cuda.get_device_name(0),'model_path':a.model_path,'allocator':os.environ['PYTORCH_CUDA_ALLOC_CONF'],'config':config})
 def encode(r):
  start=time.perf_counter();video=str(pathlib.Path(a.video_dir)/r['video_filename'])
  messages=[{'role':'user','content':[{'type':'video','video':video},{'type':'text','text':r['user_prompt']}]}]
  text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  inp=processor(text=[text],videos=[video],return_tensors='pt',cap_pixels_per_frame=True)
  assert inp['input_ids'].shape[-1]==lengths[r['sample_id']]['input_tokens']
  assert inp['video_grid_thw'].tolist()==lengths[r['sample_id']]['video_grid_thw']
  answer=processor.tokenizer(r['target']+processor.tokenizer.eos_token,add_special_tokens=False,return_tensors='pt')['input_ids']
  n=inp['input_ids'].shape[-1];inp['input_ids']=torch.cat([inp['input_ids'],answer],-1);inp['attention_mask']=torch.ones_like(inp['input_ids'])
  for k in ['mm_token_type_ids','token_type_ids']:
   if k in inp:inp[k]=torch.cat([inp[k],torch.zeros_like(answer,dtype=inp[k].dtype)],-1)
  labels=inp['input_ids'].clone();labels[:,:n]=-100;inp['labels']=labels
  inp['_sample_id']=r['sample_id'];inp['_preprocessing_seconds']=time.perf_counter()-start
  return inp
 def gpu_inputs(r):return {k:v.to('cuda:0') if isinstance(v,torch.Tensor) else v for k,v in encode(r).items() if not k.startswith('_')}
 def make_model():
  set_seed(config['seed'])
  m=AutoModelForImageTextToText.from_pretrained(a.model_path,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0')
  assert not getattr(m,'is_loaded_in_4bit',False) and not getattr(m,'is_loaded_in_8bit',False)
  modules=[n for n,v in m.named_modules() if '.language_model.' in n and isinstance(v,torch.nn.Linear) and n.rsplit('.',1)[-1] in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']]
  assert modules
  m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,bias='none',target_modules=modules,task_type='CAUSAL_LM'))
  m.config.use_cache=False;m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  assert all('lora_' in n and '.visual.' not in n for n,v in m.named_parameters() if v.requires_grad)
  return m
 class Rows(torch.utils.data.Dataset):
  def __init__(self,rows):self.rows=rows
  def __len__(self):return len(self.rows)
  def __getitem__(self,i):return self.rows[i]
 def collate(batch):assert len(batch)==1;return encode(batch[0])
 def amp_loss(m,ins):
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16):loss,out=supervised_tail_loss(m,ins)
  return loss,out
 groups=['binary','ternary'] if a.group=='all' else [a.group]
 for group in groups:
  out=P/'checkpoints'/group;out.mkdir(exist_ok=True)
  train=load(P/f'data/{group}_train.jsonl');dev=load(P/f'data/{group}_dev.jsonl')
  signature={'code':sha(__file__),'tail_helper':sha(CODE/'supervised_tail_loss_candidate.py'),'trainer':sha(CODE/'tail_trainer.py'),'config':sha(a.config),'data':sha(P/f'data/{group}_train.jsonl'),'model_path':a.model_path,'gpu_validation':sha(evidence),'cpu_input_audit':sha(audit_path)}
  if (out/'run_signature.json').exists():assert json.loads((out/'run_signature.json').read_text())==signature,'Changed protocol/data: new version required'
  else:dump(out/'run_signature.json',signature)
  if (out/'completion.json').exists():continue
  args=TrainingArguments(output_dir=str(out),num_train_epochs=2,per_device_train_batch_size=1,gradient_accumulation_steps=8,learning_rate=1e-4,lr_scheduler_type='constant',warmup_steps=0,weight_decay=.01,max_grad_norm=1.,bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},optim='adamw_torch',logging_steps=1,logging_nan_inf_filter=False,save_strategy='epoch',save_total_limit=3,seed=config['seed'],data_seed=config['seed'],remove_unused_columns=False,label_names=['labels'],report_to=[],dataloader_num_workers=0)
  status('validating_amp_and_roundtrip',group=group)
  prior=ROOT/'tail_v2/checkpoints/binary/pretraining_validation.json'
  prior_signature=ROOT/'tail_v2/checkpoints/binary/run_signature.json'
  reuse=(group=='binary' and prior.exists() and prior_signature.exists())
  if reuse:
   certificate=json.loads(prior.read_text());signature0=json.loads(prior_signature.read_text())
   assert certificate['adapter_exact_roundtrip'] and certificate['restored_optimizer_step']==4
   assert certificate['AMP_equivalence']['relative_gradient_l2']<=.02
   assert signature0['tail_helper']==sha(CODE/'supervised_tail_loss_candidate.py')
   assert signature0['trainer']==sha(CODE/'tail_trainer.py')
   assert signature0['data']==sha(P/f'data/{group}_train.jsonl')
   assert signature0['cpu_input_audit']==sha(audit_path)
   assert signature0['model_path']==a.model_path
   c0=json.loads((ROOT/'tail_v2/train_config.json').read_text())
   for key in ['r','lora_alpha','learning_rate','epochs','dtype','seed','micro_batch_size','gradient_accumulation_steps','optimizer','weight_decay','gradient_clip','AMP_bfloat16','loss_implementation','target_language']:
    assert c0[key]==config[key]
   dump(out/'pretraining_validation.json',{**certificate,'reused_from':str(prior),'reuse_sha256':sha(prior),'reason':'Only removed obsolete TrainingArguments save_safetensors; no training math/input/optimizer change. No old formal training occurred.'})
  else:
   m=make_model().train();ps=[v for v in m.parameters() if v.requires_grad]
   optimizer=torch.optim.AdamW(ps,lr=1e-4,weight_decay=.01)
   # Numerical gate under the exact AMP context used by Trainer.
   short=min((r for r in train+dev if r['label']=='A'),key=lambda r:lengths[r['sample_id']]['input_tokens'])
   ins=gpu_inputs(short);cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):full=m(**ins);loss=full.loss
   assert torch.isfinite(loss);loss.backward();expected_loss=float(loss.detach())
   reference={n:v.grad.detach().float().cpu().clone() for n,v in m.named_parameters() if v.requires_grad and v.grad is not None}
   del full,loss;optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng)
   loss,result=amp_loss(m,ins);loss.backward();err=0.;norm=0.
   for n,v in m.named_parameters():
    if v.requires_grad and v.grad is not None:
     actual=v.grad.detach().float().cpu();err+=float((actual-reference[n]).square().sum());norm+=float(reference[n].square().sum())
   rel=(err/norm)**.5;assert abs(float(loss.detach())-expected_loss)<=.01 and rel<=.02
   amp_report={'sample_id':short['sample_id'],'full_loss':expected_loss,'tail_loss':float(loss.detach()),'relative_gradient_l2':rel}
   del ins,loss,result,reference,actual,v;optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
   longest={}
   for r in train+dev:
    n=lengths[r['sample_id']]['input_tokens']+len(processor.tokenizer(r['target']+processor.tokenizer.eos_token,add_special_tokens=False)['input_ids'])
    if r['label'] not in longest or n>longest[r['label']][0]:longest[r['label']]=(n,r)
   frozen_name=next(n for n,v in m.named_parameters() if '.visual.' in n and not v.requires_grad and v.numel()>100)
   frozen_sample=dict(m.named_parameters())[frozen_name].detach().flatten()[:100].cpu().clone()
   validations=[]
   for label,(n,r) in sorted(longest.items()):
    ins=gpu_inputs(r);torch.cuda.reset_peak_memory_stats();loss,result=amp_loss(m,ins)
    assert torch.isfinite(loss);loss.backward()
    assert any(v.grad is not None and v.grad.abs().max()>0 for v in ps)
    torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True);optimizer.step()
    assert torch.equal(frozen_sample,dict(m.named_parameters())[frozen_name].detach().flatten()[:100].cpu())
    validations.append({'label':label,'sample_id':r['sample_id'],'full_tokens':n,'loss':float(loss.detach()),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
    del ins,loss,result;optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
   # Save/reload the same adapter in-place to avoid keeping two GPU adapters.
   checkpoint=out/'diagnostic_roundtrip';checkpoint.mkdir(exist_ok=True)
   expected={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(m).items()}
   m.save_pretrained(checkpoint/'adapter',safe_serialization=True)
   torch.save({'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},checkpoint/'state.pt')
   del optimizer;gc.collect();torch.cuda.empty_cache()
   weights=load_file(str(checkpoint/'adapter/adapter_model.safetensors'),device='cpu')
   assert set(weights)==set(expected) and all(torch.equal(weights[k],expected[k]) for k in expected)
   loaded=set_peft_model_state_dict(m,weights);assert not loaded.unexpected_keys
   assert all(torch.equal(expected[k],v.detach().cpu()) for k,v in get_peft_model_state_dict(m).items())
   state=torch.load(checkpoint/'state.pt',map_location='cpu',weights_only=True)
   optimizer=torch.optim.AdamW(ps,lr=1e-4,weight_decay=.01);optimizer.load_state_dict(state['optimizer'])
   assert all(int(v['step'])==3 for v in optimizer.state.values())
   torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
   ins=gpu_inputs(longest['G'][1]);torch.cuda.reset_peak_memory_stats();loss,result=amp_loss(m,ins);assert torch.isfinite(loss);loss.backward()
   torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True);optimizer.step()
   assert all(int(v['step'])==4 for v in optimizer.state.values())
   dump(out/'pretraining_validation.json',{'AMP_equivalence':amp_report,'longest_actual_supervised_steps':validations,'adapter_exact_roundtrip':True,'adapter_tensors':len(expected),'restored_optimizer_step':4,'resume_loss':float(loss.detach()),'resume_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'formal_training':False})
   del ins,loss,result,m,optimizer,ps,weights,expected,state;gc.collect();torch.cuda.empty_cache()
   assert torch.cuda.memory_allocated()<256*1024**2,'Old diagnostic tensors still live before formal model reload'
  model=make_model()
  trainer=TailTrainer(model=model,args=args,train_dataset=Rows(train),data_collator=collate,callbacks=[FiniteAndDiskGuard(out)],trace_path=out/'microsteps.jsonl')
  checkpoints=sorted(out.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
  status('training',group=group,resume=str(checkpoints[-1]) if checkpoints else None)
  start=time.perf_counter();result=trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
  assert shutil.disk_usage(P).free>=2*1024**3
  trainer.save_model(str(out/'final_adapter'));trainer.save_state()
  dump(out/'completion.json',{'group':group,'train_rows':len(train),'dev_rows':len(dev),'global_step':trainer.state.global_step,'epoch':trainer.state.epoch,'metrics':result.metrics,'runtime_this_invocation_seconds':time.perf_counter()-start,'signature':signature,'evaluation':'pending','accuracy_scored':False})
  del trainer,model,result;gc.collect();torch.cuda.empty_cache()
 status('both_training_groups_complete_evaluation_pending',groups=groups)
except Exception as e:
 import traceback
 status('failed',group=locals().get('group'),error=repr(e),traceback=traceback.format_exc())
 raise
