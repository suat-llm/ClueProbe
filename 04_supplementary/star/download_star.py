"""Download the official STAR validation file with checked byte ranges."""
import argparse
import concurrent.futures, hashlib, json, pathlib, urllib.request
URL='https://star-benchmark.s3.us-east.cloud-object-storage.appdomain.cloud/Question_Answer_SituationGraph/STAR_val.json'
parser=argparse.ArgumentParser();parser.add_argument('--root',type=pathlib.Path,required=True);a=parser.parse_args()
root=a.root.resolve()/'raw';root.mkdir(parents=True,exist_ok=True)
size=60041967
chunk=2000000
parts=root/'parts'; parts.mkdir(exist_ok=True)
def get(i):
 start=i*chunk; end=min(size-1,start+chunk-1); p=parts/str(i)
 if p.exists() and p.stat().st_size==end-start+1:return p
 req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
 with urllib.request.urlopen(req,timeout=180) as r:
  assert r.status==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
  b=r.read(); assert len(b)==end-start+1
 p.write_bytes(b);return p
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
 paths=list(pool.map(get,range((size+chunk-1)//chunk)))
p=root/'STAR_val.json'
with p.with_suffix('.assembling').open('wb') as f:
 for q in paths:f.write(q.read_bytes())
p.with_suffix('.assembling').replace(p)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='c88335ce19281d882cb9b47f8126296cddee864f4ad0cf99bebc9c0a8533097c','Official source changed; review version before sampling'
rows=json.loads(p.read_text()); assert isinstance(rows,list)
receipt={'url':URL,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'questions':len(rows)}
(root/'download_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
