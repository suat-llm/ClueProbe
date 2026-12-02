from common import *
import argparse,gc,shutil,math,traceback
ap=argparse.ArgumentParser();ap.add_argument('--condition',choices=['ternary','binary'],required=True);a=ap.parse_args()
handles=worker_guard();assert len(handles)==2
out=ROOT/'training'/a.condition;out.mkdir(parents=True,exist_ok=True)
assert not (out/'completion.json').exists() and not (out/'started.json').exists()
put(out/'started.json',{'pid':os.getpid(),'utc':now(),'condition':a.condition})
try:
 import torch,transformers,peft
 from transformers import AutoProcessor,AutoModelForImageTextToText,TrainingArguments,set_seed
 from peft import LoraConfig,get_peft_model
 from supervised_tail_loss_candidate import supervised_tail_loss
 from tail_trainer import TailTrainer,FiniteAndDiskGuard
 torch.set_num_threads(2);train=lines(ROOT/f'data/{a.condition}_train.jsonl');dev=lines(ROOT/f'data/{a.condition}_dev.jsonl')
 assert len(train)==1092 and len(dev)==124
 assert torch.__version__=='2.8.0+cu126' and transformers.__version__=='5.16.1' and peft.__version__=='0.21.2'
 lengths={r['sample_id']:r for r in read(ROOT/'data/old_cpu_lengths.json')['rows']}
 processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True,trust_remote_code=True)
 processor.save_pretrained(out/'processor_snapshot')
 def encode(row):
  start=time.perf_counter();video=str(TRAIN_VIDEOS/row['video_filename'])
  msg=[{'role':'user','content':[{'type':'video','video':video},{'type':'text','text':row['user_prompt']}]}]
  text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
  inp=processor(text=[text],videos=[video],return_tensors='pt',cap_pixels_per_frame=True)
  assert inp['video_grid_thw'].tolist()==lengths[row['sample_id']]['video_grid_thw']
  if a.condition=='ternary' and row['prompt_id']=='P1':assert inp['input_ids'].shape[-1]==lengths[row['sample_id']]['input_tokens']
  answer=processor.tokenizer(row['target']+processor.tokenizer.eos_token,add_special_tokens=False,return_tensors='pt')['input_ids']
  prefix=inp['input_ids'].shape[-1];inp['input_ids']=torch.cat([inp['input_ids'],answer],-1);inp['attention_mask']=torch.ones_like(inp['input_ids'])
  for k in ('mm_token_type_ids','token_type_ids'):
   if k in inp:inp[k]=torch.cat([inp[k],torch.zeros_like(answer,dtype=inp[k].dtype)],-1)
  labels=inp['input_ids'].clone();labels[:,:prefix]=-100;inp['labels']=labels
  assert int((labels!=-100).sum())==answer.numel()
  inp['_sample_id']=row['record_id'];inp['_preprocessing_seconds']=time.perf_counter()-start
  return inp
 def gpu(row):return {k:v.to('cuda:0') for k,v in encode(row).items() if not k.startswith('_')}
 def model(split=True):
  set_seed(CFG['seed']);m=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0')
  modules=[n for n,v in m.named_modules() if '.language_model.' in n and isinstance(v,torch.nn.Linear) and n.rsplit('.',1)[-1] in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']]
  assert modules;m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,bias='none',target_modules=modules,task_type='CAUSAL_LM'))
  m.config.use_cache=False;m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  assert all('lora_' in n and '.visual.' not in n for n,v in m.named_parameters() if v.requires_grad)
  if split: split_model(m)
  return m
 def split_model(m):
  from accelerate import dispatch_model
  layers=m.config.text_config.num_hidden_layers
  dm={'model.visual':0,'model.language_model.embed_tokens':0,'model.language_model.rotary_emb':0,'model.language_model.norm':1,'lm_head':1}
  dm.update({f'model.language_model.layers.{i}':0 if i<layers//3 else 1 for i in range(layers)})
  dispatch_model(m.base_model.model,device_map=dm)
  assert {p.device.index for p in m.parameters()}=={0,1}
  assert m.hf_device_map==dm
  return m
 # A new-prompt numerical check and longest examples precede the fresh formal model.
 m=model(split=False).train();params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
 short=min((r for r in train if r['label']=='A' and r['prompt_id']=='P0'),key=lambda r:lengths[r['sample_id']]['input_tokens']);ins=gpu(short)
 with torch.autocast('cuda',dtype=torch.bfloat16):original=m(**ins).loss
 original.backward();reference={n:p.grad.detach().float().cpu().clone() for n,p in m.named_parameters() if p.requires_grad and p.grad is not None};loss0=float(original.detach());del original
 opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 split_model(m)
 del opt,params
 params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
 with torch.autocast('cuda',dtype=torch.bfloat16):loss,result=supervised_tail_loss(m,ins)
 loss.backward();err=0.;norm=0.
 assert {n for n,p in m.named_parameters() if p.requires_grad and p.grad is not None}==set(reference)
 for n,p in m.named_parameters():
  if p.requires_grad and p.grad is not None:
   actual=p.grad.detach().float().cpu();err+=float((actual-reference[n]).square().sum());norm+=float(reference[n].square().sum())
 rel=(err/norm)**.5;assert abs(float(loss.detach())-loss0)<=.01 and rel<=.02
 numerical={'full_loss':loss0,'tail_loss':float(loss.detach()),'gradient_relative_l2':rel}
 del ins,loss,result,reference,actual,p;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 checks=[]
 for label in ('A','G','U'):
  for pid in ('P0','P1'):
   row=max((r for r in train+dev if r['label']==label and r['prompt_id']==pid),key=lambda r:lengths[r['sample_id']]['input_tokens']+len(processor.tokenizer(r['target'])['input_ids']))
   ins=gpu(row)
   for device in range(2):torch.cuda.reset_peak_memory_stats(device)
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,result=supervised_tail_loss(m,ins)
   assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
   assert all(torch.isfinite(p).all() for p in params)
   checks.append({'record_id':row['record_id'],'label':label,'prompt_id':pid,'input_tokens':int(ins['input_ids'].shape[-1]),'supervised_tokens':int((ins['labels']!=-100).sum()),'loss':float(loss.detach()),'peak_reserved_bytes':[torch.cuda.max_memory_reserved(i) for i in range(2)]})
   del ins,loss,result;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 assert max(max(x['peak_reserved_bytes']) for x in checks)<22*1024**3,'Two-GPU stress headroom below1.5GiB'
 put(out/'smoke_acceptance.json',{'passed':True,'numerical_equivalence':numerical,'longest_examples':checks,'formal_weights_reinitialized_after_smoke':True,'single_gpu_full_vs_two_gpu_tail':True,'single_process_world_size':1,'effective_batch':8})
 del opt,params,m;gc.collect();torch.cuda.empty_cache();assert all(torch.cuda.memory_allocated(i)<256*1024**2 for i in range(2))
 class Rows(torch.utils.data.Dataset):
  def __init__(self,rs):self.rows=rs
  def __len__(self):return len(self.rows)
  def __getitem__(self,i):return self.rows[i]
 def collate(batch):assert len(batch)==1;return encode(batch[0])
 args=TrainingArguments(output_dir=str(out),num_train_epochs=2,per_device_train_batch_size=1,gradient_accumulation_steps=8,learning_rate=1e-4,lr_scheduler_type='constant',warmup_steps=0,weight_decay=.01,max_grad_norm=1.,bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},optim='adamw_torch',logging_steps=1,logging_nan_inf_filter=False,save_strategy='epoch',save_total_limit=2,seed=CFG['seed'],data_seed=CFG['seed'],remove_unused_columns=False,label_names=['labels'],report_to=[],dataloader_num_workers=0)
 resume=ROOT/'resume/checkpoint-137' if DEPLOY.get('resume137') and a.condition=='ternary' else None
 if resume:
  checkpoint_files=read(ROOT/'resume_review.json')['checkpoint']
  assert all(sha(resume/n)==v['sha256'] for n,v in checkpoint_files.items())
  shutil.copy2(ROOT/'resume/committed_microsteps.jsonl',out/'microsteps.jsonl')
 class Guard(FiniteAndDiskGuard):
  def on_train_begin(self,args,state,control,model=None,optimizer=None,lr_scheduler=None,**kwargs):
   from peft import get_peft_model_state_dict
   from safetensors.torch import load_file
   assert args.world_size==1 and args.gradient_accumulation_steps==8 and args.per_device_train_batch_size==1
   assert state.global_step==(137 if resume else 0)
   evidence={'passed':True,'global_step':state.global_step,'resume_checkpoint':str(resume) if resume else None,'effective_batch':8,'world_size':1,'two_devices':sorted({p.device.index for p in model.parameters()}),'epoch':state.epoch}
   if resume:
    saved=load_file(str(resume/'adapter_model.safetensors'),device='cpu');current=get_peft_model_state_dict(model)
    assert set(saved)==set(current) and all(torch.equal(saved[k],current[k].detach().cpu()) for k in saved),'Adapter restore mismatch'
    target=torch.load(resume/'optimizer.pt',map_location='cpu',weights_only=True);actual=optimizer.state_dict()
    assert actual['param_groups']==target['param_groups'] and actual['state'].keys()==target['state'].keys()
    for k in target['state']:
     for n,v in target['state'][k].items():
      assert torch.equal(v,actual['state'][k][n].cpu()) if torch.is_tensor(v) else v==actual['state'][k][n]
    assert lr_scheduler.state_dict()==torch.load(resume/'scheduler.pt',map_location='cpu',weights_only=True)
    evidence.update(adapter_exact=True,optimizer_exact=True,scheduler_exact=True,committed_first_epoch_rows=1092)
   put(out/'restore_acceptance.json',evidence)

  def on_step_end(self,args,state,control,**kwargs):
   super().on_step_end(args,state,control,**kwargs)
   if (ROOT/'HALT.json').exists():raise RuntimeError('Project halted after another new error')
 formal=model();trainer=TailTrainer(model=formal,args=args,train_dataset=Rows(train),data_collator=collate,callbacks=[Guard(out)],trace_path=out/'microsteps.jsonl')
 put(out/'signature.json',{'condition':a.condition,'config':CFG,'train_sha':sha(ROOT/f'data/{a.condition}_train.jsonl'),'dev_sha':sha(ROOT/f'data/{a.condition}_dev.jsonl'),'freeze_sha':sha(FREEZE),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'trained_from_base_not_old_adapter':True,'recovery_lineage':{'ternary_same_run_checkpoint137':bool(resume),'binary_fresh':not bool(resume),'source_root':str(ROOT)}})
 started=time.perf_counter();result=trainer.train(resume_from_checkpoint=str(resume) if resume else None);assert trainer.state.global_step==274 and trainer.state.epoch==2.0
 assert shutil.disk_usage(out).free>2*1024**3;trainer.save_model(str(out/'final_adapter'));trainer.save_state()
 trace=lines(out/'microsteps.jsonl');expected={r['record_id'] for r in train};from collections import Counter
 assert Counter(x['sample_id'] for x in trace)==Counter({k:2 for k in expected}), 'Mixed training exposure mismatch'
 put(out/'completion.json',{'passed':True,'condition':a.condition,'train_records':1092,'train_unique_questions':546,'dev_records':124,'epochs':2,'global_step':274,'microsteps':len(trace),'each_prompt_example_seen_twice':True,'training_seconds':time.perf_counter()-started,'metrics':result.metrics,'adapter_sha256':sha(out/'final_adapter/adapter_model.safetensors'),'adapter_config_sha256':sha(out/'final_adapter/adapter_config.json'),'utc':now(),'eval_complete':False})
except BaseException as e:put(out/'STOP.json',{'utc':now(),'error':repr(e),'traceback':traceback.format_exc(),'no_auto_retry':True});raise
