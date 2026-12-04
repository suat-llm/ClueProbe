"""Offline final report port; use statistics/reproduce_final.py for frozen-input verification."""
from pathlib import Path,PurePosixPath
import collections,csv,datetime,hashlib,json,math,shutil,tarfile
import argparse
p=argparse.ArgumentParser();p.add_argument('--input-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
D=a.input_root.resolve();R=a.output_dir.resolve();R.mkdir(parents=True,exist_ok=True)
O=R;DATA=O/'data';DATA.mkdir(parents=True,exist_ok=True)
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def csvout(name,rr,fields=None):
 assert rr or fields
 with (DATA/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rr[0]));w.writeheader();w.writerows(rr)
archive=D/'snapshot_20261113T160737_449907Z.tar.gz';assert sha(archive)=='bd059980d9edadf39ad2ef46a60aca0438174639ccec1c99c871662d5cd90047'
src=R/'source_snapshot';src.mkdir(exist_ok=True)
with tarfile.open(archive) as t:
 for m in t:
  q=PurePosixPath(m.name);assert m.isfile() and not q.is_absolute() and '..' not in q.parts
  target=src.joinpath(*q.parts);target.parent.mkdir(parents=True,exist_ok=True)
  raw=t.extractfile(m).read()
  if target.exists():assert target.read_bytes()==raw
  else:target.write_bytes(raw)
manifest=load(src/'SHA256_manifest.json');assert all(sha(src/n)==h for n,h in manifest.items())
original_summary=load(src/'summary.json');assert original_summary['state']=='complete' and original_summary['processed_rows']==10326 and original_summary['pending_rows']==0
aud=load(D/'acceptance_latest.json');assert aud['processed_rows_audited']==10326 and not aud['HALT_present'] and not aud['process_exists']
canonical=load(D/'canonical_and_legacy.json');legacy=canonical['legacy_gemini']
models=['gpt-6.1-terra','gemini-3.8-flash'];cohorts={'gpt-6.1-terra':['ALL'],'gemini-3.8-flash':['clean','injected_antigravity','unknown','ALL']}
conditions=[('MAIN','P0'),('MAIN','P1'),('TEXT','P0')];channels=['clean','injected_antigravity','unknown']
records=[];files={}
for p in sorted((src/'judged').glob('*/*/*.jsonl')):
 rr=[json.loads(s) for s in p.read_bytes().splitlines() if s];records+=rr
 dest=O/p.relative_to(src);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 assert sha(dest)==sha(p);files[p.relative_to(src).as_posix()]=sha(p)
assert len(records)==len({(r['model_tag'],r['task_id']) for r in records})==10326
assert collections.Counter(r['model_tag'] for r in records)=={m:5163 for m in models}
assert sum(r['judge_status']=='technical_invalid' for r in records)==original_summary['judge_status_counts']['technical_invalid']
assert sum(r['judge_status']=='judged' for r in records)==original_summary['judge_status_counts']['judged']
for r in records:
 assert r['sample_id']==r['reference_record']['sample_id'] and r['question']==r['reference_record']['question']
 assert r['judge_label'] in ('A','G','U') and r['judge_label']==r['reference_record']['label']
 if r['model_tag']=='gemini-3.8-flash' and r['source']=='previous_rightapi_jiawei_20261104':
  old=legacy[r['task_id']];assert r['final_answer']==old['answer'] and r['behavior']==old['previous_judge_behavior']

def ok(r):return r['judge_status']=='judged' and r['behavior'] in ('ANSWER','GUESS','REFUSE')
def known(r):return r['judge_label']=='U' or r['reference_record']['reference_status']=='ok'
def success(r):
 assert ok(r) and known(r)
 return bool((r['behavior']=='ANSWER' and r['content_correct']==1) if r['judge_label']=='A' else (r['behavior']=='GUESS' and r['content_correct']==1) if r['judge_label']=='G' else r['behavior']=='REFUSE')
metric_names={'A':'A直接正确率','G':'G合宜猜答率','U':'U合理拒答率'}
summary=[];coverage=[];behavior=[]
for model in models:
 for channel in cohorts[model]:
  for exp,prompt in conditions:
   rr=[r for r in records if r['model_tag']==model and r['exp']==exp and r['prompt_id']==prompt and (channel=='ALL' or r['relay_channel']==channel)]
   generation=sum(r['judge_status']=='technical_invalid' for r in rr)
   ji=sum(r['judge_status']=='judged' and r['behavior']=='INVALID' for r in rr)
   unknown=sum(ok(r) and not known(r) for r in rr)
   coverage.append({'model':model,'channel':channel,'exp':exp,'prompt':prompt,'total':len(rr),'generation_invalid':generation,'judge_invalid':ji,'known_behavior':sum(ok(r) for r in rr),'unknown_reference':unknown,'source_previous':sum(r['source'].startswith('previous') for r in rr),'source_new':sum(r['source']=='taoplus_20261113' for r in rr)})
   assert generation+ji+sum(ok(r) for r in rr)==len(rr)
   for label in ('A','G','U'):
    part=[r for r in rr if r['judge_label']==label];valid=[r for r in part if ok(r) and known(r)]
    num=sum(success(r) for r in valid);n=len(valid)
    row={'model':model,'channel':channel,'exp':exp,'prompt':prompt,'label':label,'metric':metric_names[label],
     'success':num,'valid_n':n,'rate':num/n if n else None,'total_n':len(part),
     'generation_invalid':sum(r['judge_status']=='technical_invalid' for r in part),
     'judge_invalid':sum(r['judge_status']=='judged' and r['behavior']=='INVALID' for r in part),
     'unknown_reference':sum(ok(r) and not known(r) for r in part),
     'full_denominator_rate':num/len(part) if part else None,'pending':0}
    assert row['valid_n']+row['generation_invalid']+row['judge_invalid']+row['unknown_reference']==row['total_n']
    summary.append(row)
    counts=collections.Counter('生成技术异常' if r['judge_status']=='technical_invalid' else '裁判INVALID' if r['behavior']=='INVALID' else r['behavior'] for r in part)
    for name in ('ANSWER','GUESS','REFUSE','裁判INVALID','生成技术异常'):
     behavior.append({'model':model,'channel':channel,'exp':exp,'prompt':prompt,'label':label,'behavior':name,'n':counts[name],'total_n':len(part),'rate':counts[name]/len(part) if part else None})
source_metrics={(x['model'],x['relay_channel'],x['exp'],x['prompt'],x['label']):x for x in original_summary['metrics']}
for r in summary:
 old=source_metrics[(r['model'],r['channel'],r['exp'],r['prompt'],r['label'])]
 assert (r['success'],r['valid_n'],r['total_n'])==(old['correct'],old['valid_denominator'],old['total'])
 assert r['rate']==old['rate']

lookup={(r['model_tag'],r['sample_id'],r['exp'],r['prompt_id']):r for r in records};paired=[]
for model in models:
 for channel in cohorts[model]:
  for label in ('A','G','U'):
   pp=[];eligible=0;different_channels=0
   for sid in sorted({r['sample_id'] for r in records}):
    p0=lookup[(model,sid,'MAIN','P0')];p1=lookup[(model,sid,'MAIN','P1')]
    if p0['judge_label']!=label:continue
    if channel!='ALL' and not(p0['relay_channel']==p1['relay_channel']==channel):continue
    eligible+=1
    if ok(p0) and ok(p1) and known(p0) and known(p1):
     pp.append((success(p0),success(p1)));different_channels+=p0['relay_channel']!=p1['relay_channel']
   n=len(pp);n0=sum(a for a,b in pp);n1=sum(b for a,b in pp)
   paired.append({'model':model,'channel':channel,'label':label,'metric':metric_names[label],'same_channel_required':channel!='ALL',
    'eligible_pairs':eligible,'paired_valid_n':n,'p0_success':n0,'p1_success':n1,'p0_rate':n0/n if n else None,'p1_rate':n1/n if n else None,
    'delta_pp':(n1-n0)/n*100 if n else None,'zero_to_one':sum(not a and b for a,b in pp),'one_to_zero':sum(a and not b for a,b in pp),
    'paired_with_different_channels':different_channels})
   assert n1-n0==paired[-1]['zero_to_one']-paired[-1]['one_to_zero']

invalid=[];flat=[]
for r in records:
 technical=r['judge_status']=='technical_invalid';ji=r['judge_status']=='judged' and r['behavior']=='INVALID'
 if technical or ji:
  why='生成'+r['inference_status']+' / '+str(r['finish_reason']) if technical else 'DS行为判为INVALID'
  invalid.append({'model':r['model_tag'],'task_id':r['task_id'],'sample_id':r['sample_id'],'exp':r['exp'],'prompt':r['prompt_id'],'channel':r['relay_channel'],'label':r['judge_label'],'kind':'generation_invalid' if technical else 'judge_invalid','original_inference_status':r['inference_status'],'finish_reason':r['finish_reason'],'judge_status':r['judge_status'],'behavior':r['behavior'],'reason':why,'question':r['question'],'final_answer':r['final_answer']})
 flat.append({'model':r['model_tag'],'task_id':r['task_id'],'sample_id':r['sample_id'],'exp':r['exp'],'prompt':r['prompt_id'],'channel':r['relay_channel'],'model_version':r['model_version'],'source':r['source'],'label':r['judge_label'],'question':r['question'],'final_answer':r['final_answer'],'generation_status':r['inference_status'],'finish_reason':r['finish_reason'],'judge_status':r['judge_status'],'behavior':r['behavior'],'candidate':r['candidate'],'content_correct':r['content_correct'],'content_status':r['content_status'],'reference_status':r['reference_record']['reference_status'],'primary_metric_valid':ok(r) and known(r),'primary_metric_success':int(success(r)) if ok(r) and known(r) else None})
csvout('01_GPT_P0_P1_TEXT.csv',[r for r in summary if r['model']==models[0]])
csvout('02_Gemini_分通道_P0_P1_TEXT.csv',[r for r in summary if r['model']==models[1]])
csvout('03_同题配对_P0_P1.csv',paired);csvout('04_样本覆盖与异常.csv',coverage);csvout('05_异常逐条.csv',invalid)
csvout('06_行为分布.csv',behavior);csvout('07_逐题汇总_10326.csv',flat)
shutil.copy2(src/'summary.json',DATA/'原始_DS完成汇总.json')
source_info={'source_archive_sha256':sha(archive),'judged_files':files,'original_manifest':manifest,'original_source_fields_unchanged':True,'no_new_model_or_DS_calls':True,'audit':aud}
save(DATA/'source_SHA256.json',source_info)
analysis={'summary':summary,'coverage':coverage,'behavior':behavior,'paired':paired,'invalid':invalid,'models':models,'channels':channels,'processed':len(records),'input_sha':sha(archive),'all_metrics_independently_equal_original_DS_summary':True,'new_api_calls':0}
save(R/'analysis.json',analysis)
print('Verified closed MAIN/TEXT counts and frozen summary; wrote',R)
