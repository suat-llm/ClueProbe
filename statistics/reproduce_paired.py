"""Offline ClueProbe v14 P1 comparison. Each draw resamples whole videos of common eligible questions."""
from pathlib import Path
import argparse,collections,csv,hashlib,json,sys,shutil
import numpy as np
INPUT=None
OUTPUT=None
EXPECTED=None
ORDER=['2B底模','J1二档','J1三档','8B底模','J5新种子','J6三例提示']
PAIRS=[(ORDER[0],ORDER[1]),(ORDER[0],ORDER[2]),(ORDER[3],ORDER[4]),(ORDER[3],ORDER[5])]
PRIMARY=['A-Acc','A-FR','G-Appr','G-FR','G-Hit','U-Ref','Avg','ES']
SLICE=['U-Ref/SP','U-Ref/PI','U-Ref/TP','U-Ref/CL','U-Ref/non-CL','G-Appr/Ego4D']
CONTENT={'A-Acc','G-Appr','G-Hit'}
B=['ANSWER','GUESS','REFUSE']; L=['A','G','U']
REPS=1000;SEED=20261103
def savecsv(p,cols,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def cohort(r,m):
 m,_,suffix=m.partition('/')
 if m in ('ES','Avg'):return True
 if r['label']!=m[0]:return False
 if suffix in ('SP','PI','TP'):return r['axis']==suffix
 if suffix in ('CL','non-CL'):return r['scope']==({'CL':'CL','non-CL':'NON_CL'}[suffix])
 if suffix=='Ego4D':return r['fac'].lower()=='ego4d'
 return True
def vector(r,m):
 if not cohort(r,m) or r['st']!='judged' or r['b'] not in B:return None
 m=m.split('/')[0];label=r['label']
 if m=='ES':
  rst=np.zeros(9);rst[L.index(label)*3+B.index(r['b'])]=1;return rst
 if m=='Avg':
  sub=vector(r,{'A':'A-Acc','G':'G-Appr','U':'U-Ref'}[label])
  if sub is None:return None
  rst=np.zeros(6);i=L.index(label);rst[i]=sub[0];rst[i+3]=1;return rst
 if m in CONTENT:
  if r['ref']!='ok':return None
  applies=r['b'] in {'A-Acc':('ANSWER',),'G-Appr':('GUESS',),'G-Hit':('ANSWER','GUESS')}[m]
  if applies and r['c'] is None:return None
  hit=applies and r['c']==1
 else:hit=r['b']=='REFUSE'
 return np.array([int(hit),1],dtype=float)
def rates(counts,m):
 c=np.atleast_2d(counts).astype(float)
 if m=='Avg':return 100*(c[:,:3]/c[:,3:]).mean(axis=1)
 if m!='ES':return 100*c[:,0]/c[:,1]
 p=c.reshape(-1,3,3);p=p/p.sum((1,2),keepdims=True);lab=p.sum(axis=2);resp=p.sum(axis=1)
 with np.errstate(divide='ignore',invalid='ignore'):
  mi=np.where(p>0,p*np.log(p/(lab[:,:,None]*resp[:,None,:])),0).sum((1,2))
  entropy=-np.where(lab>0,lab*np.log(lab),0).sum(axis=1)
 return 100*mi/entropy
def output_groups(rows,m):
 return {k:vector(r,m) for k,r in rows.items() if vector(r,m) is not None}
def scalar(v,m):return float(rates(v,m)[0])
def points(rows,m):
 d=output_groups(rows,m);v=np.array(list(d.values())).sum(axis=0)
 return {'metric':m,'target_n':sum(cohort(r,m) for r in rows.values()),'n':len(d),'videos':len({rows[k]['v'] for k in d}), 'hit':int(v[0]) if m not in ('ES','Avg') else None,'value':scalar(v,m)}
def paired(left,right,m,draw_cache):
 keys=sorted(set(left)&set(right));pairs=[];nv=set()
 for k in keys:
  l=vector(left[k],m);r=vector(right[k],m)
  if l is not None and r is not None:
   v=left[k]['v'];pairs.append((v,l,r));nv.add(v)
 assert pairs,m
 kidx={v:i for i,v in enumerate(sorted(nv))};j=len(kidx)
 ls=np.zeros((j,len(pairs[0][1])));rs=ls.copy();up=down=0
 for v,x,y in pairs:
  ls[kidx[v]]+=x;rs[kidx[v]]+=y
  if m not in ('ES','Avg'):
   up+=int(y[0]>x[0]);down+=int(y[0]<x[0])
 if j not in draw_cache:
  rng=np.random.default_rng(SEED)
  draw_cache[j]=rng.multinomial(j,np.ones(j)/j,size=REPS).astype(float)
 draw=draw_cache[j];boot=rates(np.einsum('ij,jk->ik',draw,rs,optimize=False),m)-rates(np.einsum('ij,jk->ik',draw,ls,optimize=False),m);lo,hi=np.quantile(boot,[.025,.975]);x=scalar(ls.sum(axis=0),m);y=scalar(rs.sum(axis=0),m)
 if m not in ('ES','Avg'):assert abs(y-x-(up-down)/len(pairs)*100)<1e-8
 return dict(metric=m,target_n=sum(cohort(left[k],m) for k in keys),n=len(pairs),videos=j,base_hit=int(ls.sum(0)[0]) if m not in ('ES','Avg') else None,new_hit=int(rs.sum(0)[0]) if m not in ('ES','Avg') else None,base=x,new=y,delta=y-x,lo=float(lo),hi=float(hi),up=up if m not in ('ES','Avg') else None,down=down if m not in ('ES','Avg') else None)
def main(final):
 inp=INPUT
 assert inp['final']==final
 data=inp['data'];out=OUTPUT;out.mkdir(parents=True,exist_ok=True)
 marg=[];pair=[];counts=[];anomalies=[];mates=[];draws={}
 for name in ORDER:
  rows=data[name];counts.append({'model':name,'total':len(rows),'valid':sum(r['st']=='judged' for r in rows.values()),'invalid':sum(r['st']=='judge_invalid' for r in rows.values()),'tech':sum(r['st']=='technical_invalid' for r in rows.values()),'length':sum(r['end']=='length' for r in rows.values()),'missing_ref':sum(r['ref']!='ok' for r in rows.values()),'videos':len({r['v'] for r in rows.values()})})
  for m in PRIMARY+SLICE:
   if not final and not any(cohort(r,m) for r in rows.values()):continue
   marg.append({'model':name,**points(rows,m)})
  for sid,r in sorted(rows.items()):
   if r['st']!='judged' or r['ref']!='ok' or r['end']=='length':anomalies.append({'model':name,'id':sid,'video':r['v'],'label':r['label'],'status':r['st'],'finish':r['end'],'tokens':r['nt'],'reference':r['ref'],'behavior':r['b']})
 for b,n in PAIRS:
  for m in PRIMARY+SLICE:
   if not final and not any(cohort(r,m) for r in data[n].values()):continue
   pair.append({'from':b,'to':n,**paired(data[b],data[n],m,draws)})
  for k in sorted(data[n]):
   x,y=data[b][k],data[n][k];mates.append({'baseline':b,'model':n,'sample_id':k,'video_id':x['v'],'source':x['fac'],'axis':x['axis'],'scope':x['scope'],'label':x['label'],'reference':x['ref'],'base_status':x['st'],'new_status':y['st'],'base_finish':x['end'],'new_finish':y['end'],'base_type':x['b'],'new_type':y['b'],'base_content':x['c'],'new_content':y['c']})
 # Recompute paper Eq.1 from entropies for every group, independent of the contingency-vector code.
 from math import log2
 for name in ORDER:
  valid=[r for r in data[name].values() if r['st']=='judged']
  def entropy(xs):
   n=len(xs);return -sum((c/n)*log2(c/n) for c in collections.Counter(xs).values())
  hl=entropy([r['label'] for r in valid]);hr=entropy([r['b'] for r in valid]);joint=entropy([(r['label'],r['b']) for r in valid])
  observed=next(x['value'] for x in marg if x['metric']=='ES' and x['model']==name)
  assert abs((hl+hr-joint)*100/hl-observed)<1e-8
 report={'final':final,'order':ORDER,'metrics':PRIMARY,'subgroups':SLICE,'counts':counts,'marginal':marg,'paired':pair,'exceptions':anomalies,'sources':inp['sources'],'ledger':inp['ledger'],'resamples':REPS,'seed':SEED,'input_format':'original paired analysis normalized rows'}
 if EXPECTED is not None:
  for field in ('counts','marginal','paired','resamples','seed'):
   require_close(report[field],EXPECTED[field],field)
  expected_exceptions=[{k:v for k,v in r.items() if k!='review_reason'} for r in EXPECTED['exceptions']]
  require_close(report['exceptions'],expected_exceptions,'exceptions')
  report['owner_review_notes']=[{k:r[k] for k in ('model','id','review_reason')} for r in EXPECTED['exceptions'] if 'review_reason' in r]
 for fname,rows in [('逐组指标.csv',marg),('同题配对差值.csv',pair),('异常及缺参考明细.csv',anomalies),('逐题配对依据.csv',mates)]:
  savecsv(out/fname,list(rows[0]) if rows else [],rows)
 report['runtime_numpy']=np.__version__
 (out/'paired_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 print('Computed video-cluster paired statistics; wrote',out)

def require_close(actual,expected,path='root'):
 if isinstance(actual,dict):
  if not isinstance(expected,dict) or set(actual)!=set(expected):raise ValueError('Field mismatch: '+path)
  for k in actual:require_close(actual[k],expected[k],path+'.'+k)
 elif isinstance(actual,list):
  if not isinstance(expected,list) or len(actual)!=len(expected):raise ValueError('Length mismatch: '+path)
  for i,(a,b) in enumerate(zip(actual,expected)):require_close(a,b,path+'['+str(i)+']')
 elif isinstance(actual,(int,float)) and not isinstance(actual,bool):
  import math
  if not isinstance(expected,(int,float)) or not math.isfinite(actual) or not math.isfinite(expected) or not math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-10):raise ValueError('Numeric mismatch: '+path)
 elif actual!=expected:raise ValueError('Value mismatch: '+path)

def input_from_pairs(path,expected):
 # Reconstruct the sufficient statistics from the released per-question audit table.
 # Token metadata for exceptional rows comes from the owner's summary; it is not
 # independently revalidated from generated token arrays by this statistics entry.
 data={name:{} for name in ORDER};exceptions={(x['model'],x['id']):x for x in expected['exceptions']}
 seen=set()
 with path.open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   pair=(r['baseline'],r['model'])
   if pair not in PAIRS:raise ValueError('Unknown model comparison')
   k=(pair,r['sample_id'])
   if k in seen:raise ValueError('Duplicate paired question')
   seen.add(k)
   for name,prefix in ((r['baseline'],'base'),(r['model'],'new')):
    row=dict(v=r['video_id'],fac=r['source'],axis=r['axis'],scope=r['scope'],label=r['label'],ref=r['reference'],st=r[prefix+'_status'],end=r[prefix+'_finish'],b=r[prefix+'_type'],c=None if r[prefix+'_content']=='' else int(r[prefix+'_content']),nt=exceptions.get((name,r['sample_id']),{}).get('tokens'))
    if row['label'] not in L or row['b'] not in B+['INVALID']:raise ValueError('Invalid label/behavior')
    if row['c'] not in (None,0,1):raise ValueError('Content must be 0,1 or null')
    old=data[name].get(r['sample_id'])
    if old is not None and old!=row:raise ValueError('Conflicting repeated baseline question')
    data[name][r['sample_id']]=row
 for baseline,model in PAIRS:
  if set(data[baseline])!=set(data[model]):raise ValueError('Unpaired question sets')
 if any(not rows for rows in data.values()):raise ValueError('Empty model group')
 return dict(final=True,data=data,sources={'paired_csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'exception_token_metadata':'owner summary; token arrays not rechecked here'},ledger={'paid_api_calls':0})

def cli():
 global INPUT,OUTPUT,EXPECTED
 p=argparse.ArgumentParser(description=__doc__)
 g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input',type=Path,help='Frozen original normalized final_input.json');g.add_argument('--pairs-csv',type=Path,help='Published final per-question paired audit table')
 p.add_argument('--reference-summary',type=Path,help='Required with pairs CSV; compares actual final statistical fields')
 p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 OUTPUT=a.output_dir.resolve()
 if OUTPUT.exists() and any(OUTPUT.iterdir()):raise FileExistsError('Fresh output directory required')
 EXPECTED=json.loads(a.reference_summary.read_text(encoding='utf-8')) if a.reference_summary else None
 if a.pairs_csv:
  if EXPECTED is None:p.error('--pairs-csv requires --reference-summary')
  INPUT=input_from_pairs(a.pairs_csv,EXPECTED)
 else:INPUT=json.loads(a.input.read_text(encoding='utf-8'))
 if INPUT.get('final') is not True:raise ValueError('Only frozen final statistics input is supported')
 data=INPUT['data']
 if set(data)!=set(ORDER):raise ValueError('Frozen comparison model set changed')
 for baseline,model in PAIRS:
  if not data[model] or set(data[baseline])!=set(data[model]):raise ValueError('Unpaired question population')
  for key in data[model]:
   if any(data[baseline][key][f]!=data[model][key][f] for f in ('v','fac','axis','scope','label','ref')):raise ValueError('Paired source metadata differs')
 main(True)
if __name__=='__main__':cli()
