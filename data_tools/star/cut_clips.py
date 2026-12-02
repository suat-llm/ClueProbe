"""Cut exact STAR intervals on CPU; preserve input videos and record technical checks."""
from pathlib import Path
import argparse
import concurrent.futures,hashlib,json,os,subprocess,time
parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--video-root',type=Path,required=True);a=parser.parse_args()
R=a.root.resolve();D=R/'prepared';C=D/'clips';C.mkdir(parents=True,exist_ok=True)
SRC=a.video_root.resolve()
jobs=json.loads((D/'clips.json').read_text())
def run(j):
 src=SRC/(j['video_id']+'.mp4');assert src.is_file(),str(src)
 p=C/(j['question_id']+'.mp4');tmp=C/(j['question_id']+'.part.mp4')
 if not p.exists():
  cmd=['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(src),'-ss',str(j['start']),'-t',str(j['end']-j['start']),'-map','0:v:0','-an','-c:v','libx264','-threads','1','-preset','fast','-crf','18','-movflags','+faststart','-y',str(tmp)]
  z=subprocess.run(cmd,capture_output=True,text=True);assert z.returncode==0,z.stderr
  tmp.replace(p)
 z=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,duration','-of','json',str(p)],capture_output=True,text=True,check=True)
 streams=json.loads(z.stdout)['streams'];assert len(streams)==1
 s=streams[0];duration=float(s['duration']);target=j['end']-j['start']
 assert abs(duration-target)<0.15,(j,duration,target)
 assert int(s['nb_frames'])>0
 return {**j,'output':str(p.relative_to(D)),'duration':duration,'frames':int(s['nb_frames']),'width':s['width'],'height':s['height'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
try:
 results=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  for x in pool.map(run,jobs):
   results.append(x)
   tmp=D/'clip_progress.tmp';tmp.write_text(json.dumps({'state':'cutting','completed':len(results),'expected':len(jobs),'pid':os.getpid(),'unix':time.time()}));tmp.replace(D/'clip_progress.json')
 (D/'clip_validation.json').write_text(json.dumps({'clips':results,'count':len(results),'manual_review':'PENDING','formal_inference_allowed':False},ensure_ascii=False,indent=2))
 (D/'clip_progress.json').write_text(json.dumps({'state':'technical_checks_complete_manual_review_pending','completed':len(results),'expected':len(jobs)}))
 print(str(len(results))+' clips technically validated; human review remains pending',flush=True)
except BaseException as e:
 (D/'clip_error.json').write_text(json.dumps({'error':str(e),'unix':time.time()}));raise
