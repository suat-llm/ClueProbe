"""Run verified final MAIN/TEXT, closed MAIN, teacher608 or mixed statistics offline."""
import argparse,hashlib,importlib.util,json,os,platform,subprocess,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
CODE=Path(__file__).resolve().parent/'final'
QWEN='qwen_main_text_20261104'
TEACHER='train_teacher608_20261102'
def archive_dir(root, suffix):
 # Preserve signed input names without tying the reader to one project prefix.
 matches = [p for p in root.glob('*_' + suffix) if p.is_dir() and not p.is_symlink()]
 if len(matches) != 1:
  raise ValueError('Expected exactly one archive directory for ' + suffix)
 return matches[0]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def verify_bundle(root):
 spec=json.loads((REPO/'metadata/final_statistics_ports.json').read_text())
 manifest=root/'SHA256SUMS.json'
 if sha(manifest)!=spec['bundle_manifest_sha256']:raise ValueError('Original final statistics bundle manifest changed')
 rows=json.loads(manifest.read_text(encoding='utf-8'))
 for name,expected in rows.items():
  rel=Path(name)
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe bundle member path')
  p=root/rel
  if not p.is_file() or p.stat().st_size!=expected['bytes'] or sha(p)!=expected['sha256']:raise ValueError('Frozen bundle file changed: '+name)
 return sha(manifest),len(rows)
def load(name):
 s=importlib.util.spec_from_file_location('final_stats_'+name,CODE/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--report',dest='workflow',choices=['main-text','closed-main','teacher608','mixed'],required=True)
 p.add_argument('--bundle-root',type=Path,required=True,help='Original 20261202 source/data bundle root; remains read-only')
 p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--models',nargs='+',help='MAIN/TEXT expansion models; default is the final32B and Thinking pair')
 p.add_argument('--validate-only',action='store_true',help='Check original source/data SHA only; do not calculate or write outputs')
 a=p.parse_args();root=a.bundle_root.resolve();out=a.output_dir.resolve()
 if out==root or root in out.parents:raise ValueError('Outputs must be outside the frozen bundle')
 if out==REPO or REPO in out.parents and not any(d in out.parents for d in (REPO/'outputs',REPO/'runs')):raise ValueError('Use repository outputs/runs or an external directory')
 if out.exists() and any(out.iterdir()):raise FileExistsError('Fresh output directory required')
 fingerprint,n=verify_bundle(root)
 if a.validate_only:print('Verified frozen bundle files:',n,'; no statistics or API/GPU calls.');return
 if a.workflow!='main-text' and a.models:p.error('--models applies only to main-text')
 out.mkdir(parents=True,exist_ok=True)
 if a.workflow=='main-text':
  m=load('main_text');m.BASE=root;m.PROJECT=archive_dir(root,QWEN);m.POST=m.PROJECT/'postprocess';m.HIST=archive_dir(root,'judged_20261031');m.OLD=archive_dir(root,'v11_analysis_20261031')/'results';m.AUDIT=archive_dir(root,'main_judge_audit_20261103')
  models=a.models or ['Qwen3-VL-32B-Instruct','Qwen3-VL-8B-Thinking']
  if len(models)!=len(set(models)):raise ValueError('Repeated model')
  refs,meta,rows,configs,receipt,sets,summary=m.rows_and_receipt(sorted(models));pairs=m.paired(rows,sets);quality=m.quality(rows,set(models))
  for name,value in [('strict_metrics.json',summary),('paired_intervals.json',pairs),('quality.json',quality),('model_configuration.json',configs),('source_receipt.json',receipt)]:
   (out/name).write_text(m.pack(value),encoding='utf-8')
 elif a.workflow=='teacher608':
  m=load('teacher608');m.ROOT=archive_dir(root,TEACHER);m.P=m.ROOT/'judge_pending';m.D=m.P/'run_data';m.O=out;m.main()
 else:
  script='closed_main.py' if a.workflow=='closed-main' else 'mixed.py'
  source=archive_dir(root,QWEN)/('closed_results_ds_20261113' if a.workflow=='closed-main' else 'train_followup/comparison_mixed_20261113')
  args=[sys.executable,str(CODE/script),'--input-root',str(source),'--output-dir',str(out)]
  if a.workflow=='mixed':args+=['--teacher-root',str(archive_dir(root,TEACHER))]
  env={k:v for k,v in os.environ.items() if not k.endswith(('_API_KEY','_TOKEN','_RELAY_KEY'))}
  subprocess.run(args,env=env,check=True)
 import numpy as np
 receipt={'workflow':a.workflow,'original_bundle_manifest_sha256':fingerprint,'frozen_bundle_files':n,'python':platform.python_version(),'numpy':np.__version__,'portable_source_sha256':{p.name:sha(p) for p in CODE.glob('*.py')},'paid_api_calls':0,'gpu_calls':0,'html_or_workbook_rendering':False,'historical_version_or_serialization_identity_claimed':False}
 (out/'portable_reproduction.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 # A post-run audit makes unintended modifications to frozen inputs visible.
 verify_bundle(root)
 print('Offline final statistics completed:',a.workflow,'; output:',out)
if __name__=='__main__':main()
