from pathlib import Path
import os,json,hashlib,time,subprocess,fcntl,datetime
R=Path(os.environ['CLUEPROBE_SUPP_ROOT'])
def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));os.replace(t,p)
def acquire(out):
 def inv():
  s=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  return [dict(zip(('i','uuid','free','util'),[int(v[0]),v[1],int(v[2]),int(v[3])])) for row in s.splitlines() if (v:=[x.strip() for x in row.split(',')])]
 while True:
  for g in inv():
   if g['i']!=int(os.environ['CLUEPROBE_SUPP_GPU']):continue
   if g['free']<19000 or g['util']>3:continue
   f=(Path.home()/f".clueprobe_gpu_{g['i']}.lock").open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   time.sleep(10);a={x['i']:x for x in inv()}[g['i']]
   if a['free']>=19000 and a['util']<=3:
    os.environ['CUDA_VISIBLE_DEVICES']=g['uuid'];put(out/'gpu.json',g);return f
   f.close()
  put(out/'status.json',{'state':'waiting_for_gpu','utc':now()});time.sleep(30)
def input_video(processor,video,prompt):
 from qwen_vl_utils import process_vision_info
 from transformers.video_utils import VideoMetadata
 msg=[{'role':'user','content':[{'type':'video','video':str(video),'fps':2.0},{'type':'text','text':prompt}]}]
 text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
 images,videos,_=process_vision_info(msg,return_video_kwargs=True,return_video_metadata=True,image_patch_size=processor.video_processor.patch_size)
 assert len(videos)==1
 frames=[int(x) for x in videos[0][1]['frames_indices']]
 inp=processor(text=[text],images=images,videos=[v for v,_ in videos],video_metadata=[VideoMetadata(**m) for _,m in videos],do_sample_frames=False,padding=True,return_tensors='pt')
 return inp,frames
