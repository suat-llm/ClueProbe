"""LADDER/INDUCE routing around the unchanged original MAIN Thinking generator."""
import argparse, collections, fcntl, hashlib, importlib.metadata as md
import importlib.util, json, math, os, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
CODE=Path(__file__).resolve().parent
ROOT=None
WEIGHTS=None
TAG="Qwen3-VL-8B-Thinking"
REV="92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b"
CORE_REL="original_main_core.py"
CORE_SHA="92c5aff760e1a2661e6ed986d7eb88e45d7096e4594d4ff7df27dac11d925d45"
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise ValueError(msg)
require(digest(CODE/CORE_REL)==CORE_SHA,"Original MAIN source changed")
spec=importlib.util.spec_from_file_location("original_main_core",CODE/CORE_REL)
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
from run_qwen2b import PROMPTS,key,read_rows,validate,smoke_jobs,FIELDS
require(PROMPTS==core.PROMPTS,"Prompt mismatch")
def rid(j):return "|".join([TAG,*key(j)])
def device_map_metadata(model):return {k:str(v) for k,v in (getattr(model,"hf_device_map",None) or {}).items()}
def selected(phase):
 rows=read_rows(ROOT/"data/inference_jobs.jsonl")
 require(len(rows)==7784 and len({key(x) for x in rows})==7784,"Manifest count/duplicates")
 validate(rows,ROOT)
 from collections import Counter
 require(Counter(x["exp"] for x in rows)=={"LADDER":990,"INDUCE":6794},"Canonical experiment counts changed")
 import sys
 sys.path.insert(0,str(CODE.parents[1]/"src"))
 from video_ooc.manifest import validate_jobs
 validate_jobs(rows,ROOT)
 return smoke_jobs(rows) if phase=="smoke" else rows
def protocol():
 identity=core.model_identity(WEIGHTS,TAG,REV)
 return {"version":"Thinking_LADDER_INDUCE_20261109_native_core_v1","model_tag":TAG,"revision":REV,
 "source_hashes":{n:digest(CODE/n) for n in [CORE_REL,"run_thinking.py","run_qwen2b.py"]},
 "manifest_sha256":digest(ROOT/"data/inference_jobs.jsonl"),
 "model_identity":identity,
 "prompts":PROMPTS,"max_new_tokens":2048,"do_sample":False,"num_beams":1,"use_cache":True,
 "dtype":"bfloat16","attention":"sdpa","processor":"original native, cap_pixels_per_frame=True, no sampling overrides",
 "seed":20261104,"timing":"CUDA-synchronized preprocessing+generation+decode, excluding serialization/IO",
 "packages":{n:md.version(n) for n in ["torch","torchvision","transformers","tokenizers","accelerate","torchcodec","av"]}}
def protocol_hash(p):return hashlib.sha256(json.dumps(p,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def validate_record(r,j,sha,eos_ids):
 require(all(r.get(k)==j[k] for k in FIELDS),f"Input mismatch {key(j)}")
 require(r["request_id"]==rid(j) and r["model_tag"]==TAG and r["model_version"]==f"Qwen/{TAG}@{REV}","Identity mismatch")
 require(r["protocol_sha256"]==sha and r["max_new_tokens"]==2048,"Protocol mismatch")
 require(r["prompt_text"]==PROMPTS[j["prompt_id"]].format(question=j["question"]),"Prompt changed")
 ids=r["generated_token_ids"]
 require(isinstance(ids,list) and 0<len(ids)<=2048 and all(isinstance(t,int) and t>=0 for t in ids),"Tokens invalid")
 require(r["output_tokens"]==len(ids) and isinstance(r["input_tokens"],int) and r["input_tokens"]>0,"Usage invalid")
 reason="eos" if ids[-1] in eos_ids else "length" if len(ids)==2048 else "other"
 require(r["finish_reason"]==reason and reason!="other","Unexpected generation termination")
 expected=core.split_decoded(r["raw_answer"],True,reason=="length")
 require(expected==(r["thinking"],r["final_answer"],r["inference_status"],r["response_status"]),"Parsing mismatch")
 require(math.isfinite(r["latency_s"]) and r["latency_s"]>0 and r["latency_s"]==r["elapsed_seconds"],"Timing invalid")
 if j["input_mode"]=="none":
  require(all(r[k] is None for k in ["num_frames","sampled_frame_indices","video_grid_thw"]),"TEXT has visual tensors")
 else:
  idx=r["sampled_frame_indices"];grid=r["video_grid_thw"]
  require(isinstance(idx,list) and len(idx)>0 and r["num_frames"]==len(idx) and all(isinstance(x,int) and x>=0 for x in idx),"Frame audit invalid")
  require(isinstance(grid,list) and len(grid)==1 and len(grid[0])==3 and all(x>0 for x in grid[0]),"Video grid invalid")
def read_existing(phase,jobs,sha,eos):
 expected={key(j):j for j in jobs};done={};counts=collections.Counter()
 for path in sorted((ROOT/phase).glob(f"*/{TAG}/*.jsonl")):
  for r in read_rows(path):
   k=key(r); require(k in expected and k not in done,"Unexpected or duplicate output")
   require(path==ROOT/phase/r["exp"]/TAG/f"{r['prompt_id']}_{r['input_mode']}.jsonl","Wrong output group")
   validate_record(r,expected[k],sha,eos);done[k]=r;counts[r["response_status"]]+=1
 return done,counts
def main():
 global ROOT,WEIGHTS
 ap=argparse.ArgumentParser();ap.add_argument("--phase",choices=["smoke","results"],required=True)
 ap.add_argument("--root",type=Path,required=True,help="Writable run root containing data/inference_jobs.jsonl and relative videos")
 ap.add_argument("--model-path",type=Path,required=True);ap.add_argument("--gpu-index",type=int,required=True)
 ap.add_argument("--validate-only",action="store_true",help="Validate sources, canonical input and model identity without loading GPU")
 a=ap.parse_args();ROOT=a.root.resolve();WEIGHTS=a.model_path.resolve()
 require(ROOT!=CODE and CODE not in ROOT.parents,"Use a writable run directory outside the source directory")
 jobs=selected(a.phase);core.model_identity(WEIGHTS,TAG,REV)
 if a.validate_only:
  print(json.dumps({"validated":True,"selected_jobs":len(jobs),"original_core_sha256":CORE_SHA,"gpu_loaded":False}));return
 os.environ["CUDA_VISIBLE_DEVICES"]=str(a.gpu_index)
 os.environ["VIDEO_OOC_GPU_INDICES"]=str(a.gpu_index)
 os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"

 phase=a.phase;state=ROOT/"runtime";state.mkdir(parents=True,exist_ok=True)
 with (state/"experiment.lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  require(not (state/"STOP.json").exists(),"STOP requires diagnosis")
  jobs=selected(phase);p=protocol();sha=protocol_hash(p)
  expected_versions={"torch":"2.8.0+cu126","torchvision":"0.23.0+cu126","transformers":"5.16.1","tokenizers":"0.23.1","accelerate":"1.14.0","torchcodec":"0.7.0","av":"15.1.0"}
  require(p["packages"]==expected_versions,"Original environment mismatch")
  frozen=ROOT/"protocol.json"
  if frozen.exists():require(json.loads(frozen.read_text())==p,"Frozen protocol changed")
  else:core.atomic_json(frozen,p)
  if phase=="results":
   review=json.loads((ROOT/"smoke_acceptance.json").read_text())
   require(review["passed"] and review["count"]==50 and review["protocol_sha256"]==sha,"Smoke gate not passed")
  weights=WEIGHTS
  identity=core.model_identity(weights,TAG,REV)
  gc=json.loads((weights/"generation_config.json").read_text());eos=gc["eos_token_id"];eos=set(eos if isinstance(eos,list) else [eos])
  done,counts=read_existing(phase,jobs,sha,eos);current=None
  def status(s,**more):core.atomic_json(state/f"{phase}_status.json",dict(state=s,phase=phase,pid=os.getpid(),updated_at=core.utc(),completed=len(done),expected=len(jobs),counts=dict(counts),protocol_sha256=sha,current=current,**more))
  try:
   status("loading")
   import torch
   from transformers import AutoModelForImageTextToText,AutoProcessor,set_seed
   require(torch.cuda.device_count()==1,"Exactly one locked GPU required")
   require(os.environ.get("PYTORCH_CUDA_ALLOC_CONF")=="expandable_segments:True","Allocator mismatch")
   set_seed(20261104);torch.set_num_threads(2)
   processor=AutoProcessor.from_pretrained(weights,local_files_only=True)
   model=AutoModelForImageTextToText.from_pretrained(weights,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda:0").eval()
   require(not getattr(model,"is_quantized",False),"Unexpected quantization")
   require(all(x.is_cuda for x in model.parameters()),"CPU offload forbidden")
   require(all(x.dtype==torch.bfloat16 for x in model.parameters() if x.is_floating_point()),"Dtype mismatch")
   device=model.get_input_embeddings().weight.device
   core.atomic_json(state/f"{phase}_device.json",dict(utc=core.utc(),pid=os.getpid(),gpu_name=torch.cuda.get_device_name(0),visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],physical_gpu_indices=os.environ["VIDEO_OOC_GPU_INDICES"],parameter_devices=dict(collections.Counter(str(x.device) for x in model.parameters())),hf_device_map=device_map_metadata(model)))
   for j in jobs:
    if key(j) in done:continue
    current=dict(zip(["exp","sample_id","variant","prompt_id","input_mode"],key(j)));status("running")
    source={"sample_id":j["sample_id"],"video_id":Path(j["video_file"]).stem if j["video_file"] else None,"video_relative_path":j["video_file"],"question_zh":j["question"]}
    args=SimpleNamespace(model_tag=TAG,exp="MAIN" if j["input_mode"]!="none" else "TEXT",prompt=j["prompt_id"],dataset_root=ROOT,model_revision=REV,physical_gpu_indices=[int(os.environ["VIDEO_OOC_GPU_INDICES"])])
    r=core.generate_one(source,args,processor,model,torch,device,eos)
    content=([{"type":"video","video":str(ROOT/j["video_file"])}] if j["input_mode"]!="none" else [])
    content.append({"type":"text","text":PROMPTS[j["prompt_id"]].format(question=j["question"])})
    rendered=processor.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
    r["rendered_input_sha256"]=hashlib.sha256(rendered.encode()).hexdigest()
    r.update(j);r.update(request_id=rid(j),protocol_sha256=sha,protocol_version=p["version"],source_main_core_sha256=CORE_SHA)
    validate_record(r,j,sha,eos)
    path=ROOT/phase/j["exp"]/TAG/f"{j['prompt_id']}_{j['input_mode']}.jsonl";path.parent.mkdir(parents=True,exist_ok=True)
    core.append_row(path,r);done[key(j)]=r;counts[r["response_status"]]+=1
    status("running");print(json.dumps(dict(completed=len(done),expected=len(jobs),key=key(j),status=r["response_status"],tokens=r["output_tokens"],latency=r["latency_s"]),ensure_ascii=False),flush=True)
   current=None;status("complete")
  except BaseException as exc:
   failure=dict(utc=core.utc(),pid=os.getpid(),phase=phase,current=current,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),completed=len(done),protocol_sha256=sha)
   core.append_row(state/"errors.jsonl",failure);core.atomic_json(state/"STOP.json",failure);status("stopped_error",error_type=type(exc).__name__,error=str(exc))
   raise
if __name__=="__main__":main()

