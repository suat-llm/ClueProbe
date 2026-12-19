"""Collect missing final statistics source only; never import or execute collected code."""
import argparse,ast,hashlib,json,re,sys
from pathlib import Path
QWEN='clueprobe_qwen_main_text_20261104'
TEACHER='clueprobe_train_teacher608_20261102'
ENTRIES={
 'main_text':QWEN+'/postprocess/charts/merge_dashboard.py',
 'closed_main_report':QWEN+'/closed_results_ds_20261113/report_20261114/analyze.py',
 'closed_main_counts':QWEN+'/closed_results_ds_20261113/closed_worker.py',
 'closed_induce_counts':QWEN+'/closed_ladder_induce_ds_20261114/worker.py',
 'closed_induce_recovery':QWEN+'/closed_ladder_induce_ds_20261114/recovery_20261116/resume_once.py',
 'teacher608':TEACHER+'/judge_pending/finalize_train_scoring.py',
 'mixed_comparison':QWEN+'/train_followup/comparison_mixed_20261113/analyze.py',
}
SKIP={'.git','.venv','venv','site-packages','__pycache__','node_modules'}
SECRET=re.compile(rb'\b(?:sk-[A-Za-z0-9_-]{24,}|hf_[A-Za-z0-9]{24,}|AIza[A-Za-z0-9_-]{30,})|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')
def collect(workspace,output,includes=()):
 workspace=Path(workspace).resolve();output=Path(output).resolve()
 if not workspace.is_dir():raise FileNotFoundError(workspace)
 if output==workspace or workspace in output.parents:raise ValueError('Output must be outside the source workspace')
 if output.exists():raise FileExistsError('Use a new output directory; never merge source versions')
 candidates=set();found={};missing={}
 for label,relative in ENTRIES.items():
  path=workspace/relative
  if not path.exists():
   folder, tail = relative.split('/', 1)
   matches = list(workspace.glob('*_' + folder.removeprefix('clueprobe_')))
   if len(matches)==1:
    path=matches[0]/tail
  if path.is_file():
   found[label]=str(path.relative_to(workspace));candidates.add(path)
   # Sibling and direct parent helpers cover static imports in the supplied index.
   # Explicit includes can add deeper/project-specific helper trees.
   candidates.update(path.parent.glob('*.py'));candidates.update(path.parent.parent.glob('*.py'))
  else:missing[label]=relative
 for relative in includes:
  rel=Path(relative)
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Include must be a safe workspace-relative directory')
  directory=(workspace/rel).resolve()
  if workspace not in directory.parents and directory!=workspace:raise ValueError('Include escapes source workspace')
  if not directory.is_dir():raise FileNotFoundError(directory)
  candidates.update(directory.rglob('*.py'))
 files={};withheld={};payload={}
 for path in sorted(candidates):
  rel=path.relative_to(workspace)
  if any(t in SKIP for t in rel.parts) or path.suffix!='.py':continue
  name=rel.as_posix()
  if path.is_symlink() or workspace not in path.resolve().parents:withheld[name]='symlink/outside workspace';continue
  if any(t in path.name.lower() for t in ('secret','credential','private_key')):withheld[name]='sensitive filename';continue
  b=path.read_bytes()
  if len(b)>2_000_000:withheld[name]='source unexpectedly large';continue
  if SECRET.search(b):withheld[name]='credential/private-key pattern; content not copied';continue
  try:ast.parse(b,filename=name)
  except (SyntaxError,UnicodeError):withheld[name]='not valid Python3 source';continue
  payload[name]=b;files[name]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
 blocked={label:path for label,path in found.items() if path not in files}
 report={'scope':'internal source collection, not approved public release','entrypoints':found,'missing_entrypoints':missing,'blocked_entrypoints':blocked,'files':files,'withheld':withheld,'collected_code_executed':False,'data_or_weights_collected':False,'credential_check':'known-pattern and filename screening; collected sources remain internal pending review','dependency_completeness':'direct sibling/parent helpers plus explicit includes; static discovery is not a complete runtime proof'}
 output.mkdir(parents=True)
 for name,b in payload.items():
  p=output/'sources'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 (output/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 return report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--include-directory',action='append',default=[],help='Additional safe relative Python helper tree; may repeat')
 a=p.parse_args();r=collect(a.workspace_root,a.output_dir,a.include_directory)
 print(json.dumps({'copied_python_files':len(r['files']),'missing_entrypoints':list(r['missing_entrypoints']),'blocked_entrypoints':list(r['blocked_entrypoints']),'withheld_files':list(r['withheld']),'executed':False},ensure_ascii=False,indent=2))
 if r['missing_entrypoints'] or r['blocked_entrypoints'] or r['withheld']:raise SystemExit(2)
if __name__=='__main__':main()
