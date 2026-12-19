"""Offline reproduction of final STAR J2 groups with an explicit versioned replacement."""
import argparse,collections,hashlib,json,math
from pathlib import Path
MODELS=('base','guess-aware','guess-aware-mixed')
LANGUAGES=('en','zh')
BEHAVIORS=('ANSWER','GUESS','REFUSE','INVALID')
RATE_KEYS=('ANSWER','GUESS','REFUSE','appropr','hit')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):return [json.loads(l) for l in Path(path).read_bytes().splitlines() if l.strip()]
def summarize(records):
 counts=collections.defaultdict(collections.Counter);seen=set();population={}
 for r in records:
  key=r['job_id']
  if key in seen:raise ValueError('Duplicate STAR judgment')
  seen.add(key)
  if r['model'] not in MODELS or r['language'] not in LANGUAGES:raise ValueError('Unknown STAR condition')
  if key!=r['model']+'.STAR_'+r['question_id']+'_'+r['language']:raise ValueError('STAR routing mismatch')
  if r['judge_label']!='G' or r['content_rule']!='A_core_agreement':raise ValueError('Changed reference/scoring rule')
  b=r['behavior'];c=r['content_correct']
  if b not in BEHAVIORS:raise ValueError('Invalid behavior')
  if b in ('ANSWER','GUESS'):
   if type(c) is not int or c not in (0,1):raise ValueError('Missing or malformed content score')
  elif c is not None:raise ValueError('REFUSE/INVALID must not carry content score')
  q=r['question_id'];reference=r['reference_answer']
  if q in population and population[q]!=reference:raise ValueError('Different reference for the same STAR question')
  population[q]=reference
  g=counts[r['model'],r['language']];g['total']+=1;g['valid']+=b!='INVALID';g[b]+=1
  g['length']+=r['finish_reason']=='length';g['appropr']+=b=='GUESS' and c==1;g['hit']+=b in ('ANSWER','GUESS') and c==1
 if len(records)!=1800 or len(population)!=300 or len(counts)!=6:raise ValueError('Frozen STAR population changed')
 output=[]
 for model in MODELS:
  for language in LANGUAGES:
   c=counts[model,language]
   if c['total']!=300 or c['valid']+c['INVALID']!=300 or not c['valid']:raise ValueError('Group denominator mismatch')
   output.append(dict(model=model,language=language,**{k:c[k] for k in ('total','valid','INVALID','length','ANSWER','GUESS','REFUSE','appropr','hit')},rates={k:c[k]/c['valid'] for k in RATE_KEYS}))
 return output

def compare_groups(actual,expected):
 if len(actual)!=len(expected):raise ValueError('Group count differs from final summary')
 for left,right in zip(actual,expected):
  if left.keys()!=right.keys():raise ValueError('Final summary field mismatch')
  for key in left:
   if key=='rates':
    if left[key].keys()!=right[key].keys() or any(not math.isclose(left[key][k],right[key][k],rel_tol=1e-12,abs_tol=1e-12) for k in left[key]):raise ValueError('Rate differs from final summary')
   elif left[key]!=right[key]:raise ValueError('Final count/condition mismatch: '+key)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--judgments',type=Path,nargs='+',required=True)
 p.add_argument('--replacement',type=Path,required=True);p.add_argument('--replacement-raw',type=Path,required=True)
 p.add_argument('--reference-summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 sources=[*a.judgments,a.replacement,a.replacement_raw,a.reference_summary]
 if a.output.resolve() in {p.resolve() for p in sources} or a.output.exists():raise FileExistsError('Use a fresh output file outside input paths')
 expected=json.loads(a.reference_summary.read_text(encoding='utf-8'))
 if sha(a.replacement)!=expected['judged_sha256'] or sha(a.replacement_raw)!=expected['source_sha256']:raise ValueError('Replacement differs from frozen final source')
 rs=[r for p in a.judgments for r in rows(p)];index={r['job_id']:r for r in rs}
 if len(index)!=len(rs):raise ValueError('Duplicate input judgment')
 replacement=rows(a.replacement);raw=rows(a.replacement_raw)
 if len(replacement)!=1 or len(raw)!=1:raise ValueError('Exactly one versioned replacement is required')
 new=replacement[0];generated=raw[0];key=expected['changed_job']
 if key not in index or new['job_id']!=key or generated['job_id']!=key:raise ValueError('Replacement routing mismatch')
 if generated['final_answer']!=new['final_answer'] or generated['finish_reason']!='eos' or not generated['valid']:raise ValueError('Replacement generation is not a valid paired source')
 for field in ('model','language','question_id','sample_id','question','reference_answer'):
  if index[key][field]!=new[field]:raise ValueError('Replacement changes frozen question/reference')
 new=dict(new,finish_reason=generated['finish_reason']);index[key]=new
 groups=summarize(list(index.values()));compare_groups(groups,expected['groups'])
 report={'groups':groups,'source_hashes':{str(p.name):sha(p) for p in sources},'single_replacement_verified':True,'paid_api_calls':0,'raw_generation_reaudit':'replacement answer/finish paired only; prior token arrays and judge ledger not rerun'}
 if len(report['source_hashes'])!=len(sources):raise ValueError('Use distinct source basenames for unambiguous provenance')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print('Recomputed frozen STAR groups and matched final counts/rates; wrote',a.output)
if __name__=='__main__':main()
