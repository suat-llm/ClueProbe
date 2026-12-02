import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,pathlib,json,hashlib,gc,torch
from transformers import AutoProcessor
ap=argparse.ArgumentParser();ap.add_argument('--project',required=True);ap.add_argument('--model',required=True);ap.add_argument('--video-dir',required=True);a=ap.parse_args()
p=pathlib.Path(a.project);torch.set_num_threads(2)
try:
 import cv2
 cv2.setNumThreads(2)
except ImportError:pass
rows={r['sample_id']:r for name in ['ternary_train.jsonl','ternary_dev.jsonl'] for r in [json.loads(l) for l in (p/'data'/name).read_text().splitlines()]}
audit=json.loads((p/'runtime/cpu_preprocess_all608.json').read_text());old={r['sample_id']:r for r in audit['rows']}
processor=AutoProcessor.from_pretrained(a.model,trust_remote_code=True)
results=[]
for sid in sorted(old):
 r=rows[sid];video=str(pathlib.Path(a.video_dir)/r['video_filename'])
 msg=[{'role':'user','content':[{'type':'video','video':video},{'type':'text','text':r['user_prompt']}]}]
 text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
 ins=processor(text=[text],videos=[video],return_tensors='pt',cap_pixels_per_frame=True)
 assert ins['input_ids'].shape[-1]==old[sid]['input_tokens']
 assert ins['video_grid_thw'].tolist()==old[sid]['video_grid_thw']
 hashes={k:{'sha256':hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest(),'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in ins.items() if isinstance(v,torch.Tensor)}
 results.append({'sample_id':sid,'tensors':hashes});del ins;gc.collect()
 if len(results)%25==0:
  (p/'runtime/cpu_audit_progress.json').write_text(json.dumps({'processed':len(results),'expected':608}))
  print(json.dumps({'processed':len(results),'expected':608}),flush=True)
report={'status':'all608_real_inputs_same_token_counts_and_video_grids','model_path':a.model,'video_dir':a.video_dir,'rows':results,'torch':torch.__version__,'gpu_used':False}
(p/'runtime/cpu_cross_server_all608_inputs.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False))
