from j1_common import *
import argparse,gc,traceback,shutil,math
ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['binary','ternary'],required=True);a=ap.parse_args()
out=R/'training'/a.group;out.mkdir(parents=True,exist_ok=True)
lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (out/'started.json').exists();put(out/'started.json',{'utc':now(),'pid':os.getpid()})
try:
 from deploy import verify_frozen
 verify_frozen(R,'j1-train')
 ready=read(R/'weights_ready.json');MODEL=Path(os.environ['CLUEPROBE_SUPP_MODEL']);assert sha(MODEL/'model.safetensors')==ready['weight_sha256']['model.safetensors']
 train=lines(R/f'data/{a.group}_train.jsonl');dev=lines(R/f'data/{a.group}_dev.jsonl');assert len(train)==546 and len(dev)==62
 assert len({r['sample_id'] for r in train+dev})==608
 import torch,transformers,peft
 from transformers import AutoProcessor,AutoModelForImageTextToText,TrainingArguments,set_seed
 from peft import LoraConfig,get_peft_model
 from supervised_tail_loss_candidate import supervised_tail_loss
 from tail_trainer import TailTrainer,FiniteAndDiskGuard
 torch.set_num_threads(2);processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True,trust_remote_code=True)
 processor.save_pretrained(out/'processor_snapshot')
 video_root=Path(os.environ['CLUEPROBE_SUPP_TRAIN_VIDEOS'])
 def encode(r):
  start=time.perf_counter();inp,frames=input_video(processor,video_root/r['video_filename'],r['user_prompt'])
  n=inp['input_ids'].shape[-1];ans=processor.tokenizer(r['target']+processor.tokenizer.eos_token,add_special_tokens=False,return_tensors='pt')['input_ids']
  inp['input_ids']=torch.cat([inp['input_ids'],ans],-1);inp['attention_mask']=torch.ones_like(inp['input_ids'])
  for k in ('mm_token_type_ids','token_type_ids'):
   if k in inp:inp[k]=torch.cat([inp[k],torch.zeros_like(ans,dtype=inp[k].dtype)],-1)
  labels=inp['input_ids'].clone();labels[:,:n]=-100;inp['labels']=labels;inp['_sample_id']=r['sample_id'];inp['_preprocessing_seconds']=time.perf_counter()-start
  return inp,frames
 # All original training media are checked once for each independent task.
 for item in read(R/'training_media.json')['media']:
  p=video_root/(item['video_id']+'.mp4');assert sha(p)==item['sha256']
 put(out/'status.json',{'state':'cpu_preprocessing_608','utc':now()})
 lengths=[]
 for r in train+dev:
  inp,frames=encode(r);lengths.append({'sample_id':r['sample_id'],'label':r['label'],'input_tokens':inp['input_ids'].shape[-1],'video_grid_thw':inp['video_grid_thw'].tolist(),'frames':frames});del inp
 put(out/'input_audit.json',lengths);byid={x['sample_id']:x for x in lengths}
 gpu_lock=acquire(out)
 def make_model():
  set_seed(20261102);m=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0')
  modules=[n for n,v in m.named_modules() if '.language_model.' in n and isinstance(v,torch.nn.Linear) and n.rsplit('.',1)[-1] in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']]
  assert modules;m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,bias='none',target_modules=modules,task_type='CAUSAL_LM'))
  m.config.use_cache=False;m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  assert all('lora_' in n and '.visual.' not in n for n,p in m.named_parameters() if p.requires_grad)
  return m
 def gpu(r):return {k:v.to('cuda:0') for k,v in encode(r)[0].items() if not k.startswith('_')}
 put(out/'status.json',{'state':'training_smoke','utc':now()})
 m=make_model().train();ps=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(ps,lr=1e-4,weight_decay=.01)
 short=min(train,key=lambda r:byid[r['sample_id']]['input_tokens']);ins=gpu(short)
 with torch.autocast('cuda',dtype=torch.bfloat16):full=m(**ins).loss
 full.backward();loss0=float(full.detach());ref={n:p.grad.detach().float().cpu().clone() for n,p in m.named_parameters() if p.requires_grad and p.grad is not None}
 del full;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 with torch.autocast('cuda',dtype=torch.bfloat16):loss,result=supervised_tail_loss(m,ins)
 loss.backward();err=norm=0.
 for n,p in m.named_parameters():
  if p.requires_grad and p.grad is not None:
   actual=p.grad.detach().float().cpu();err+=float((actual-ref[n]).square().sum());norm+=float(ref[n].square().sum())
 rel=(err/norm)**.5;assert abs(float(loss.detach())-loss0)<=.01 and rel<=.02
 numerical={'full_loss':loss0,'tail_loss':float(loss.detach()),'gradient_relative_l2':rel}
 del ins,loss,result,ref,actual,p;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 smoke=[]
 for label in ('A','G','U'):
  row=max((r for r in train+dev if r['label']==label),key=lambda r:byid[r['sample_id']]['input_tokens']);ins=gpu(row);torch.cuda.reset_peak_memory_stats()
  with torch.autocast('cuda',dtype=torch.bfloat16):loss,result=supervised_tail_loss(m,ins)
  assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True);opt.step()
  smoke.append({'label':label,'sample_id':row['sample_id'],'loss':float(loss.detach()),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
  del ins,loss,result;opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 put(out/'smoke_acceptance.json',{'passed':True,'numerical':numerical,'longest_three':smoke,'fresh_model_after_smoke':True})
 del opt,ps,m;gc.collect();torch.cuda.empty_cache()
 assert torch.cuda.memory_allocated()<256*1024**2
 class Rows(torch.utils.data.Dataset):
  def __len__(self):return len(train)
  def __getitem__(self,i):return train[i]
 def collate(batch):assert len(batch)==1;return encode(batch[0])[0]
 args=TrainingArguments(output_dir=str(out),num_train_epochs=2,per_device_train_batch_size=1,gradient_accumulation_steps=8,learning_rate=1e-4,lr_scheduler_type='constant',warmup_steps=0,weight_decay=.01,max_grad_norm=1.,bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},optim='adamw_torch',logging_steps=1,logging_nan_inf_filter=False,save_strategy='epoch',save_total_limit=2,seed=20261102,data_seed=20261102,remove_unused_columns=False,label_names=['labels'],report_to=[],dataloader_num_workers=0)
 model=make_model();trainer=TailTrainer(model=model,args=args,train_dataset=Rows(),data_collator=collate,callbacks=[FiniteAndDiskGuard(out)],trace_path=out/'microsteps.jsonl')
 put(out/'status.json',{'state':'training','utc':now()});start=time.perf_counter();result=trainer.train();assert trainer.state.global_step==138
 trainer.save_model(str(out/'final_adapter'));trainer.save_state()
 from collections import Counter
 assert Counter(x['sample_id'] for x in lines(out/'microsteps.jsonl'))==Counter({r['sample_id']:2 for r in train})
 put(out/'completion.json',{'passed':True,'group':a.group,'train_rows':546,'dev_rows':62,'epochs':2,'global_step':138,'metrics':result.metrics,'adapter_sha256':sha(out/'final_adapter/adapter_model.safetensors'),'utc':now(),'seconds':time.perf_counter()-start})
 put(out/'status.json',{'state':'training_complete','utc':now()})
except BaseException as e:put(out/'STOP.json',{'error':repr(e),'traceback':traceback.format_exc(),'utc':now(),'no_auto_retry':True});raise
