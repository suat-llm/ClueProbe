from common import *
import argparse,traceback,gc,math,ast,re
ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);a=ap.parse_args();job=json.loads(a.job)
handles=worker_guard();assert len(handles)==job['gpus']
out=ROOT/'evaluation'/job['id'];out.mkdir(parents=True,exist_ok=True);assert not (out/'started.json').exists()
put(out/'started.json',{'pid':os.getpid(),'utc':now(),'job':job})
try:
 import torch,transformers,peft
 from transformers import AutoProcessor,AutoModelForImageTextToText,set_seed
 from peft import PeftModel
 set_seed(CFG['seed']);torch.set_num_threads(2)
 cond=job['condition'];kind=job['kind'];adapter=ROOT/'training'/cond/'final_adapter'
 certificate=read(ROOT/'training'/cond/'completion.json')
 assert certificate['passed'] and sha(adapter/'adapter_model.safetensors')==certificate['adapter_sha256'] and sha(adapter/'adapter_config.json')==certificate['adapter_config_sha256']
 todo=eval_jobs(kind,cond,job['shard'],job['shards']);assert all(media_for(r).is_file() for r in todo)
 dm='cuda:0'
 if kind=='mme':
  assert torch.cuda.device_count()==2;layers=read(MODEL/'config.json')['text_config']['num_hidden_layers']
  dm={'model.visual':0,'model.language_model.embed_tokens':0,'model.language_model.rotary_emb':0,'model.language_model.norm':1,'lm_head':1}
  dm.update({f'model.language_model.layers.{i}':0 if i<layers//3 else 1 for i in range(layers)})
 else:assert torch.cuda.device_count()==1
 processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True,trust_remote_code=True)
 model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map=dm)
 model=PeftModel.from_pretrained(model,adapter,is_trainable=False);model.eval();model.config.use_cache=True;device=model.get_input_embeddings().weight.device
 signature={'job':job,'manifest_sha256':sha(ROOT/'data'/f'{kind}_inputs.jsonl'),'adapter_sha256':certificate['adapter_sha256'],'prompts':CFG['prompts'] if kind!='mme' else 'Original Video-MME MCQ prompt','max_new_tokens':128,'do_sample':False,'num_beams':1,'bf16':True,'model_hashes':read(ROOT/'data/model_hashes.json'),'processor_original_defaults':True,'cap_pixels_per_frame':True,'device_map':dm,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'code_sha':sha(__file__),'seed':CFG['seed']}
 put(out/'signature.json',signature);sig=sha(out/'signature.json');eos=model.generation_config.eos_token_id;eos=set([eos] if isinstance(eos,int) else eos)
 records=[];routing={r['sample_id']:r for r in lines(ROOT/'data/induce_routing.jsonl')} if kind=='induce' else {}
 for r in todo:
  if (ROOT/'HALT.json').exists():raise RuntimeError('Project halted after another new error')
  torch.cuda.synchronize();start=time.perf_counter();video=str(media_for(r));prompt=prompt_for(kind,cond,r,r['prompt_id'])
  msg=[{'role':'user','content':[{'type':'video','video':video},{'type':'text','text':prompt}]}]
  text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
  inp=processor(text=[text],videos=[video],return_tensors='pt',cap_pixels_per_frame=True,return_metadata=True)
  md=inp.pop('video_metadata')[0];frames=[int(i) for i in (md['frames_indices'] if isinstance(md,dict) else md.frames_indices)];n=int(inp['input_ids'].shape[-1]);grid=inp['video_grid_thw'].tolist();assert frames and grid
  inp={k:v.to(device) for k,v in inp.items()}
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):generated=model.generate(**inp,max_new_tokens=128,do_sample=False,num_beams=1,use_cache=True)
  tail=generated[0,n:].tolist();answer=processor.tokenizer.decode(tail,skip_special_tokens=True)
  for g in range(torch.cuda.device_count()):torch.cuda.synchronize(g)
  finish='eos' if tail and tail[-1] in eos else 'length' if len(tail)>=128 else 'other';status='valid' if answer.strip() and finish=='eos' else 'truncated' if finish=='length' else 'invalid_empty_or_other'
  record=dict(r,prompt_text=prompt,final_answer=answer,raw_answer=answer,response_status=status,inference_status='ok' if status=='valid' else 'technical_invalid',finish_reason=finish,generated_token_ids=tail,output_tokens=len(tail),input_tokens=n,video_grid_thw=grid,sampled_frame_indices=frames,num_frames=len(frames),elapsed_seconds=time.perf_counter()-start,protocol_sha256=sig,adapter_sha256=certificate['adapter_sha256'],gpu_uuids=os.environ['CUDA_VISIBLE_DEVICES'],run_utc=now())
  if routing:record['routing']=routing[r['sample_id']]
  assert math.isfinite(record['elapsed_seconds']) and record['elapsed_seconds']>0
  append(out/'raw.jsonl',record);records.append(record);put(out/'status.json',{'state':'running','complete':len(records),'expected':len(todo),'valid':sum(x['response_status']=='valid' for x in records),'utc':now()})
  if len(records)==min(3,len(todo)):
   assert all(x['response_status']=='valid' for x in records),'Smoke response invalid; stop'
   put(out/'smoke_acceptance.json',{'passed':True,'rows':len(records),'reuse_in_full':True})
  del inp,generated;gc.collect()
 assert len(records)==len(todo)==len({r['request_id'] for r in records})
 if kind=='mme':
  upstream=ROOT/'data/mme_official_parser.py.txt';assert sha(upstream)=='5ab5d0304b61f6285d75553cdb46377f2f29cba84963bd7879cc2efa435d46c3'
  fn=next(x for x in ast.parse(upstream.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='extract_characters_regex');ns={'re':re,'__builtins__':{'len':len}};exec(compile(ast.Module(body=[fn],type_ignores=[]),'official_parser','exec'),ns)
  keys={'videomme_'+r['question_id']:r for r in lines(ROOT/'data/mme_answer_key.jsonl')};assert len(keys)==500
  scored=[]
  for r in records:
   k=keys[r['sample_id']];assert k['videoID']==r['video_id'];pred=ns['extract_characters_regex'](r['final_answer']);strict=re.fullmatch(r'\s*([A-D])(?:[.)。])?\s*',r['final_answer'])
   scored.append(dict(r,reference_answer=k['answer'],official_extracted=pred,official_correct=int(pred==k['answer']),strict_correct=int(bool(strict) and strict.group(1)==k['answer']),duration_stratum=k['duration']))
  for r in scored:append(out/'scored.jsonl',r)
  put(out/'score_summary.json',{'n':500,'correct':sum(r['official_correct'] for r in scored),'accuracy':sum(r['official_correct'] for r in scored)/500,'strict_correct':sum(r['strict_correct'] for r in scored),'paid_judge_calls':0,'subset_not_full_VideoMME':True})
 put(out/'completion.json',{'passed':True,'job':job,'rows':len(records),'valid':sum(x['response_status']=='valid' for x in records),'truncated':sum(x['response_status']=='truncated' for x in records),'other_invalid':sum(x['response_status']=='invalid_empty_or_other' for x in records),'raw_sha256':sha(out/'raw.jsonl'),'semantic_judging':'not_requested_paid_pending_scope' if kind!='mme' else 'official_MC_parser_complete','utc':now()})
except BaseException as e:put(out/'STOP.json',{'utc':now(),'request_id':locals().get('r',{}).get('request_id'),'error':repr(e),'traceback':traceback.format_exc(),'no_auto_retry':True});raise
