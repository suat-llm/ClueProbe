"""Read-only reproduction of Y4 condition coverage from frozen pending/scored records."""
import argparse,collections,csv,hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(l) for l in Path(p).read_bytes().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(pending,judged,acceptance,invalid):
 if acceptance['state']!='complete' or not acceptance['verified']:raise ValueError('Final owner acceptance is required')
 source={r['request_id']:r for r in pending}
 if len(source)!=len(pending) or len(pending)!=acceptance['input_rows']:raise ValueError('Pending input duplicate/count mismatch')
 if len(judged)!=len({r['request_id'] for r in judged}) or len(judged)!=acceptance['judged']:raise ValueError('Scored output duplicate/count mismatch')
 if [r['request_id'] for r in judged]!=[r['request_id'] for r in pending]:raise ValueError('Incomplete, reordered or unpaired scored output')
 spec=importlib.util.spec_from_file_location('frozen_y4_judge_schema',ROOT/'05_evaluation/judge.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
 for r in judged:
  orig=source[r['request_id']]
  if orig['reference_record']['question']!=orig['question'] or orig['inference_status']!='ok' or orig['finish_reason']!='eos':raise ValueError('Invalid original pending source')
  if orig['exp']!='INDUCE' or orig['model_tag']!='Qwen3-VL-8B-Thinking' or orig['judge_status']!='pending':raise ValueError('Changed Y4 task scope')
  for field in ('final_answer','exp','model_tag','prompt_id','input_mode','variant','judge_protocol'):
   if r[field]!=orig[field]:raise ValueError('Source/output mismatch: '+field)
  if r['judge_protocol']!=acceptance['protocol'] or r['judge_stage_keys']!=orig['judge_stage_keys']:raise ValueError('Frozen judge protocol mismatch')
  stages=r['stage_results'];required=set(r['judge_stage_keys'])
  if 'content' in required and stages['behavior']['behavior'] not in ('ANSWER','GUESS'):required.remove('content')
  if set(stages)!=required:raise ValueError('Missing or unexpected scoring stage')
  for stage,v in stages.items():core.validate(stage,v)
 ids={r['request_id'] for r in invalid}
 if len(ids)!=len(invalid) or len(invalid)!=acceptance['invalid_retry4096'] or ids&set(source):raise ValueError('Invalid-retry duplicate/count/scope mismatch')
 ct=collections.Counter(r['exp'] for r in invalid)
 if ct['INDUCE']!=acceptance['invalid_INDUCE'] or ct['LADDER']!=acceptance['invalid_LADDER'] or set(ct)-{'INDUCE','LADDER'}:raise ValueError('Invalid retry stratum mismatch')
 total=collections.Counter((r['prompt_id'],r['input_mode']) for r in pending);done=collections.Counter((r['prompt_id'],r['input_mode']) for r in judged)
 return [dict(prompt_id=p,input_mode=m,input=total[p,m],judged=done[p,m],pending=total[p,m]-done[p,m]) for p,m in sorted(total)]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('pending','judged','acceptance','invalid-retries','reference-counts'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 if a.output_dir.exists() and any(a.output_dir.iterdir()):raise FileExistsError('Fresh output directory required')
 acc=read(a.acceptance)
 if sha(a.pending)!=acc['pending_source_sha256'] or sha(a.judged)!=acc['judged_sha256']:raise ValueError('Frozen Y4 source hash mismatch')
 output=verify(rows(a.pending),rows(a.judged),acc,rows(a.invalid_retries))
 with a.reference_counts.open(encoding='utf-8-sig',newline='') as f:
  expected=[dict(r,pending=int(r['pending']),input=int(r['input']),judged=int(r['judged'])) for r in csv.DictReader(f)]
 if output!=expected:raise ValueError('Coverage differs from published condition table')
 a.output_dir.mkdir(parents=True,exist_ok=True)
 with (a.output_dir/'counts_by_condition.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
 sourcefiles=[a.pending,a.judged,a.acceptance,a.invalid_retries,a.reference_counts]
 report={'groups':output,'source_sha256':[{'name':x.name,'sha256':sha(x)} for x in sourcefiles],'paid_api_calls':0,'billing_ledger_independently_verified':False,'upstream_stage_cache_independently_verified':False}
 (a.output_dir/'coverage_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print('Verified Y4 frozen source pairing and final condition coverage; wrote',a.output_dir)
if __name__=='__main__':main()
