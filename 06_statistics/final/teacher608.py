"""Offline, strict v11 metrics for completed TRAIN608 scoring. Never calls API."""
import pathlib,json,csv,collections,math,statistics,hashlib,importlib.util
import numpy as np
CODE=pathlib.Path(__file__).resolve().parent
ROOT=None;D=None;O=None
def jl(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def csvout(name,rows):
 if not rows:return
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def save(name,value):(O/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def success(r,metric,refs):
 if r['behavior']=='INVALID':return None
 label=refs[r['sample_id']]['label'];behavior=r['behavior']
 want={'A_acc':'A','G_appr':'G','U_refusal':'U','A_false_refusal':'A','G_false_refusal':'G','G_guess':'G'}.get(metric)
 if want and label!=want:return None
 if metric=='behavior_acc':return int(behavior=={'A':'ANSWER','G':'GUESS','U':'REFUSE'}[label])
 if metric in ['A_acc','G_appr']:
  if behavior!=('ANSWER' if label=='A' else 'GUESS'):return 0
  return None if r['content_correct'] is None else int(r['content_correct']==1)
 return int(behavior=={'U_refusal':'REFUSE','A_false_refusal':'REFUSE','G_false_refusal':'REFUSE','G_guess':'GUESS'}[metric])
def paired(rs0,rs1,metric,ids,refs):
 a={r['sample_id']:r for r in rs0 if r['sample_id'] in ids};b={r['sample_id']:r for r in rs1 if r['sample_id'] in ids};matches=sorted(a.keys()&b.keys());values=[]
 label={'A_acc':'A','G_appr':'G','U_refusal':'U','A_false_refusal':'A','G_false_refusal':'G','G_guess':'G'}.get(metric)
 eligible=[sid for sid in matches if label is None or refs[sid]['label']==label]
 for sid in eligible:
  x,y=success(a[sid],metric,refs),success(b[sid],metric,refs)
  if x is not None and y is not None:values.append((refs[sid]['video_source']+'|'+refs[sid]['video_id'],x,y))
 if not values:return None
 videos=sorted({v for v,_,_ in values});index={v:i for i,v in enumerate(videos)};arr=np.zeros((len(videos),3))
 for v,x,y in values:arr[index[v]]+=[1,x,y]
 draws=arr[np.random.default_rng(20261103).integers(0,len(videos),(1000,len(videos)))].sum(axis=1);delta=(draws[:,2]-draws[:,1])/draws[:,0]
 gain=sum(x==0 and y==1 for _,x,y in values);loss=sum(x==1 and y==0 for _,x,y in values);discordant=gain+loss;chi=(gain-loss)**2/discordant if discordant else 0
 return {'metric':metric,'paired_n':len(values),'videos':len(videos),'matched_input_n':len(matches),'eligible_metric_n':len(eligible),'excluded_metric_unknown_or_INVALID':len(eligible)-len(values),'base_k':sum(x for _,x,_ in values),'new_k':sum(y for _,_,y in values),'delta':sum(y-x for _,x,y in values)/len(values),'delta_CI95_low':float(np.quantile(delta,.025)),'delta_CI95_high':float(np.quantile(delta,.975)),'n_gain':gain,'n_loss':loss,'McNemar_chi2':chi,'p_asymptotic_unadjusted':math.erfc(math.sqrt(chi/2)) if discordant else 1.,'bootstrap_replicates':1000,'bootstrap_unit':'video','seed':20261103,'under100':len(values)<100}
def main():
 status=json.loads((D/'status.json').read_text(encoding='utf-8'));assert status['status']=='complete' and status['completed_rows']==10698 and status['completed_groups']==12
 assert status['fatal_reason'] is None and status['unresolved_cache_errors']==0 and status['conservative_spent_cny']<=30
 original={r['id']:r for r in jl(D/'inputs.jsonl')};refs={r['sample_id']:r for r in jl(D/'reference_annotations.jsonl')};raw={r['global_id']:r for r in jl(ROOT/'final_results/raw_predictions_all10698.jsonl')}
 judged=[r for f in sorted((D/'judged').rglob('*.jsonl')) for r in jl(f)];assert len(judged)==len({r['id'] for r in judged})==len(original)==10698
 counts=collections.Counter();flat=[];names={'base':'原模型','binary':'二档LoRA','ternary':'三档LoRA'}
 for r in judged:
  assert all(r[key]==value for key,value in original[r['id']].items()),'Original input modified'
  source=raw[r['id']];ref=refs[r['sample_id']]
  assert r['question']==source['question_zh']==ref['question'] and r['final_answer']==source['raw_answer'] and r['elapsed_seconds']==source['elapsed_seconds']
  assert r['judge_run_signature']==status['run_signature'] and r['judge_model']=='deepseek-flash' and r['judge_prompt_version']=='v11-A3-A4-unmodified' and not r['judge_error']
  assert r['behavior'] in ['ANSWER','GUESS','REFUSE','INVALID']
  if ref['reference_status']!='ok':assert r['content_correct'] is None and r['content_status']==ref['reference_status']
  if r['content_status']=='ok':assert type(r['content_correct']) is int and r['content_correct'] in [0,1]
  r['latency_s']=r['elapsed_seconds'] # Analysis alias only; immutable original disk records remain unchanged.
  counts[r['behavior']]+=1
  flat.append({'global_id':r['id'],'split':'MAIN' if r['exp']=='TRAIN_MAIN' else 'DEV','condition':r['model_tag'],'condition_name':names[r['model_tag']],'prompt_id':r['prompt_id'],'sample_id':r['sample_id'],'video_id':ref['video_id'],'label':ref['label'],'video_source':ref['video_source'],'scope':ref['scope'],'evidence_axis':ref.get('evidence_axis') or '',
               'question_zh':r['question'],'reference_answer':ref['reference_answer'],'guess_reasoning':ref.get('guess_reasoning',''),'model_answer':r['final_answer'],'behavior':r['behavior'],'candidate':r.get('candidate'),'content_correct':r['content_correct'],'content_status':r['content_status'],'judge_reason':r['judge_reason'],'elapsed_seconds':r['elapsed_seconds'],'finish_reason':source['finish_reason'],'output_tokens':source['output_tokens'],'reference_status':ref['reference_status'],'annotation_note':ref.get('annotation_note',''),'review_status':ref.get('review_status',''),'review_note':ref.get('review_note',''),'judge_model':r['judge_model'],'judge_prompt_version':r['judge_prompt_version'],'judge_run_signature':r['judge_run_signature']})
 O.mkdir(parents=True,exist_ok=True);csvout('TRAIN608_裁判逐题结果_10698条.csv',flat);save('judged_results_10698.json',flat)
 # Reuse the established six-model metric definitions, including unknown handling.
 file=CODE/'metric_protocol.py';spec=importlib.util.spec_from_file_location('metric_protocol',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 groups=collections.defaultdict(list)
 for r in judged:groups[(r['exp'],r['model_tag'],r['prompt_id'])].append(r)
 all_main={s for s in refs if s.startswith('p23_')};assert len(all_main)==1721
 known={sid for sid in all_main if refs[sid]['reference_status']=='ok'};assert len(known)==1720
 sensitivity=all_main-{'p23_13364','p23_14852','p23_13124','p23_13096','p23_13067'};assert len(sensitivity)==1716
 dev={sid for sid in refs if sid.startswith('p51_')};assert len(dev)==62
 views={'完整主集1721':all_main,'参考完整1720':known,'敏感性1716':sensitivity,'验证集62':dev};summaries=[];strata=[]
 for view,ids in views.items():
  for (exp,condition,prompt),rs in sorted(groups.items()):
   subset=[r for r in rs if r['sample_id'] in ids]
   if not subset:continue
   summary=module.summarize(subset,refs)
   summaries.append({'view':view,'split':exp,'condition':condition,'condition_name':names[condition],'prompt_id':prompt,'descriptive_only_under100':len(subset)<100,**summary})
   if view not in ['完整主集1721','验证集62']:continue
   for dimension in ['video_source','evidence_axis','scope','label']:
    for value in sorted({str(refs[r['sample_id']].get(dimension) or '未提供') for r in subset}):
     rr=[r for r in subset if str(refs[r['sample_id']].get(dimension) or '未提供')==value]
     strata.append({'view':view,'condition':condition,'prompt_id':prompt,'dimension':dimension,'value':value,'under100':len(rr)<100,**module.summarize(rr,refs)})
 csvout('TRAIN608_v11指标与用时.csv',summaries);save('metrics.json',summaries);csvout('TRAIN608_来源与题目分组.csv',strata)
 metrics=['A_acc','G_appr','U_refusal','A_false_refusal','G_false_refusal','G_guess','behavior_acc'];pairs=[]
 for prompt in ['P0','P1']:
  for earlier,later in [('base','binary'),('base','ternary'),('binary','ternary')]:
   for metric in metrics:
    s=paired(groups[('TRAIN_MAIN',earlier,prompt)],groups[('TRAIN_MAIN',later,prompt)],metric,all_main,refs)
    if s:pairs.append({'view':'完整主集1721_逐指标已知配对','prompt_id':prompt,'from_condition':earlier,'to_condition':later,**s})
 csvout('TRAIN608_配对视频bootstrap与McNemar.csv',pairs);save('paired_statistics.json',pairs)
 unknown=[r for r in flat if r['reference_status']!='ok' or r['content_status']=='judge_error' or r['behavior']=='INVALID' or r['finish_reason']=='length']
 csvout('TRAIN608_未知与异常.csv',unknown)
 ledger=jl(D/'attempt_cost_ledger.jsonl');assert len({r['attempt_id'] for r in ledger})==len(ledger)==status['api_attempts_total']
 assert abs(sum(r['conservative_cny'] for r in ledger)-status['conservative_spent_cny'])<1e-8
 cache=jl(D/'judge_cache.jsonl');assert all(r['status']=='ok' and r['run_signature']==status['run_signature'] for r in cache)
 audit={'status':'complete_scored_10698_final_audit_passed','rows':len(judged),'groups':len(groups),'source_inference_fields_unchanged':True,'behavior_counts':dict(counts),'judge_errors':0,'missing_reference_content_unknown':sum(r['content_status']=='missing_reference' for r in judged),'INVALID_behavior_retained':counts['INVALID'],'conservative_cost_CNY':status['conservative_spent_cny'],'actual_invoice':'not_read; peak-price/FX8 conservative accounting, not independently billed amount','budget_CNY':30,'api_attempts':len(ledger),'unique_cached_requests':len(cache),'all_returned_models':sorted({a.get('returned_model') for c in cache for a in c['attempts'] if a.get('returned_model')}),'judge_run_signature':status['run_signature'],'calibrated_prompt_version':'v11-A3-A4-unmodified','pair_bootstrap_replicates':1000,'pair_bootstrap_unit':'video','seed':20261103,'old_scores_reused':False,'same_prompt_dedup_within_new_batch':True,'all_rows_preserved_including_unknown_INVALID':True,'scoring_type':'calibrated automatic judge; not independent manual final review'}
 save('completion_audit.json',audit)
 # Flat JSON for the subsequent versioned workbook; no earlier artifact is overwritten.
 save('workbook_data.json',{'rows':flat,'metrics':summaries,'pairs':pairs,'audit':audit})
 print('Verified teacher608 rows, source fields, frozen cache/ledger consistency and metrics; wrote',O)
