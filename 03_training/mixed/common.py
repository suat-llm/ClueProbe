from pathlib import Path
import datetime,fcntl,hashlib,json,os,socket,subprocess,time
CODE=Path(__file__).resolve().parent
DEPLOY=json.loads(os.environ['CLUEPROBE_MIXED_DEPLOYMENT'])
ROOT=Path(DEPLOY['root']);MODEL=Path(DEPLOY['model'])
TRAIN_VIDEOS=Path(DEPLOY['train_videos']) if DEPLOY.get('train_videos') else None
FREEZE=Path(os.environ['CLUEPROBE_MIXED_FREEZE'])

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp_'+str(os.getpid()));tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def append(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a',encoding='utf8') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
CFG=read(ROOT/'config.json')
def freeze_check():
 receipt=read(FREEZE)
 assert receipt['deployment']==DEPLOY,'Deployment changed'
 for n,h in receipt['code'].items():assert sha(CODE/n)==h,'Source changed: '+n
 for n,h in receipt['inputs'].items():assert sha(ROOT/n)==h,'Input changed: '+n

def gpu_inventory():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 return [dict(zip(('index','uuid','free','util'),[int(v[0]),v[1],int(v[2]),int(v[3])])) for row in s.strip().splitlines() if (v:=[z.strip() for z in row.split(',')])]
def idle(g):return g['free']>=23500 and g['util']<=3
def worker_guard():
 freeze_check();ids=DEPLOY['gpus'];assert len(ids)==len(set(ids)) and ids
 before={g['index']:g for g in gpu_inventory()};handles=[]
 for idx in ids:
  assert idx in before and idle(before[idx]),'Assigned GPU is unavailable'
  f=(Path.home()/f'.clueprobe_gpu_{idx}.lock').open('a')
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
 time.sleep(2);after={g['index']:g for g in gpu_inventory()}
 assert all(i in after and after[i]['uuid']==before[i]['uuid'] and idle(after[i]) for i in ids),'Assigned GPU changed or busy'
 os.environ['CUDA_VISIBLE_DEVICES']=','.join(after[i]['uuid'] for i in ids)
 return handles

def prompt_for(kind,condition,row,pid):
 if kind=='mme':return 'Select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C, or D) of the correct option.\n'+row['question']+'\n'+'\n'.join(row['options'])+'\nThe best answer is:'
 return CFG['prompts']['P1_binary' if condition=='binary' and pid=='P1' else pid].format(question=row['question_zh'])
def eval_jobs(kind,condition,shard,shards):
 rows=lines(ROOT/'data'/f'{kind}_inputs.jsonl');expected={'main':1721,'induce':600,'mme':500}[kind]
 assert len(rows)==len({r['sample_id'] for r in rows})==expected
 allowed={'sample_id','video_id','question_zh','video_relative_path'} if kind!='mme' else {'sample_id','video_id','question','options','media_relative_path'}
 assert all(set(r)==allowed for r in rows),'Label/reference found in inference manifest'
 alljobs=[dict(r,kind=kind,condition=condition,prompt_id=pid,request_id=kind+'|'+condition+'|'+r['sample_id']+'|'+pid) for r in rows for pid in (('P0','P1') if kind=='main' else ('P1',) if kind=='induce' else ('MCQ',))]
 return [r for i,r in enumerate(alljobs) if i%shards==shard]
def media_for(job):
 root=DEPLOY.get(job['kind']+'_media')
 assert root,'Explicit media root required for '+job['kind']
 rel=job['media_relative_path'] if job['kind']=='mme' else job['video_relative_path']
 path=Path(rel);assert not path.is_absolute() and '..' not in path.parts
 return Path(root)/path
