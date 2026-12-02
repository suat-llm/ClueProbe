"""Shared offline checks for frozen J1/J5/J6 execution inputs."""
import hashlib,json,os
from pathlib import Path
CODE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def safe_file(root,name):
 p=Path(name)
 if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe relative path')
 f=Path(root)/p
 if not f.is_file():raise FileNotFoundError(f)
 return f

def verify_frozen(root,profile):
 expected=read(CODE/'frozen_inputs.json')[profile];actual=read(Path(root)/'freeze.json')
 if os.environ.get('CLUEPROBE_SUPP_EXECUTION')=='1':
  protocol=read(Path(root)/'portable_protocol.json')
  if protocol['original_freeze_sha256']!=sha(Path(root)/'freeze.json'):raise ValueError('Execution freeze changed')
  for n,h in protocol['code'].items():
   if sha(CODE/n)!=h:raise ValueError('Portable source changed before worker execution')
 if actual!=expected:raise ValueError('Archived execution freeze does not match selected profile')
 # Old source hashes are compared to their archived receipts. Executed portable code
 # is hashed separately in portable_protocol.json; never replace a frozen input hash.
 for name,h in expected.items():
  if name.endswith('.py'):continue
  if sha(safe_file(root,name))!=h:raise ValueError('Frozen input changed: '+name)
 return expected

def model_manifest(checkpoint,path):
 meta=read(path)
 if not isinstance(meta,dict) or not meta:raise ValueError('Nonempty frozen model manifest required')
 for name,v in meta.items():
  h=v['sha256'] if isinstance(v,dict) else v
  if sha(safe_file(checkpoint,name))!=h:raise ValueError('Checkpoint file changed: '+name)
