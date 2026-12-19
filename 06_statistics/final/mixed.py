"""Offline final report port; use statistics/reproduce_final.py for frozen-input verification."""
from pathlib import Path
import json,csv,collections,hashlib,math,shutil,statistics
import argparse
p=argparse.ArgumentParser();p.add_argument('--input-root',type=Path,required=True);p.add_argument('--teacher-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);cli_args=p.parse_args()
R=cli_args.output_dir.resolve();S=cli_args.input_root.resolve()/'sources';O=R;O.mkdir(parents=True,exist_ok=True);(O/'data').mkdir(exist_ok=True)
NAMES={'base':'微调前','old_ternary':'旧三档 P1-only','new_ternary':'新三档 P0/P1','old_binary':'旧两档 P1-only','new_binary':'新两档 P0/P1*'};ORDER=list(NAMES)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(name,data):
 assert data;keys=list(data[0])
 with (O/'data'/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in data:w.writerow({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],(dict,list)) else r[k] for k in keys})
oldmain=[r for r in read(S/'old_main/judged.json') if r['split']=='MAIN'];oldraw={(r['condition'],r['sample_id'],r['prompt_id']):r for r in rows(S/'old_main/raw_predictions.jsonl') if r['split'].lower()=='main'}
newjudged=rows(S/'new_judged/judged_rows.jsonl');newcfg=read(S/'new_inference/config.json');base={(r['sample_id'],r['prompt_id']):r for r in oldmain if r['condition']=='base'}
main=[];reference_mismatch=[];input_mismatch=[]
def technical(r):return r.get('finish_reason')=='length' or r.get('inference_status') not in (None,'ok') or r.get('response_status') in ('truncated','invalid_empty_or_other')
for r in oldmain:
 raw=oldraw[(r['condition'],r['sample_id'],r['prompt_id'])];assert r['model_answer']==raw['raw_answer'];cond='base' if r['condition']=='base' else 'old_'+r['condition']
 main.append(dict(model=cond,model_name=NAMES[cond],prompt_id=r['prompt_id'],sample_id=r['sample_id'],video_id=r['video_id'],label=r['label'],question=r['question_zh'],reference=r['reference_answer'],reference_status=r['reference_status'],answer=r['model_answer'],behavior=r['behavior'],content_correct=r['content_correct'],technical_invalid=technical(raw),judge_invalid=r['behavior']=='INVALID',finish_reason=raw['finish_reason'],output_tokens=raw['output_tokens'],input_tokens=raw['input_tokens'],grid=raw['video_grid_thw'],prompt_version='原P0' if r['prompt_id']=='P0' else '原P1含猜测句',source='old_main/judged.json',judge_reason=r['judge_reason']))
for r in newjudged:
 if r['kind']!='main':continue
 ref=r['reference_record'];b=base[(r['sample_id'],r['prompt_id'])];cond='new_'+r['condition']
 for k in ('label','video_id','reference_status','reference_answer'):
  if ref.get(k)!=b.get(k):reference_mismatch.append((r['request_id'],k))
 main.append(dict(model=cond,model_name=NAMES[cond],prompt_id=r['prompt_id'],sample_id=r['sample_id'],video_id=r['video_id'],label=ref['label'],question=r['question_zh'],reference=ref['reference_answer'],reference_status=ref['reference_status'],answer=r['final_answer'],behavior=r['behavior'],content_correct=r['content_correct'],technical_invalid=technical(r),judge_invalid=r['behavior']=='INVALID' and not technical(r),finish_reason=r['finish_reason'],output_tokens=r['output_tokens'],input_tokens=r['input_tokens'],grid=r['video_grid_thw'],prompt_version='原P0' if r['prompt_id']=='P0' else '新两档P1删猜测句' if r['condition']=='binary' else '原P1含猜测句',source='new_judged/judged_rows.jsonl',judge_reason=json.dumps(r['judge_results'],ensure_ascii=False)))
 raw=oldraw[('base',r['sample_id'],r['prompt_id'])]
 assert r['video_grid_thw']==raw['video_grid_thw']
 expected_delta=-16 if r['condition']=='binary' and r['prompt_id']=='P1' else 0
 if r['input_tokens']-raw['input_tokens']!=expected_delta:input_mismatch.append((r['request_id'],r['input_tokens']-raw['input_tokens'],expected_delta))
assert not reference_mismatch and not input_mismatch
assert len(main)==17210 and len({(r['model'],r['prompt_id'],r['sample_id']) for r in main})==17210
question_ids={r['sample_id'] for r in main};assert len(question_ids)==1721
unknown_ids=sorted({r['sample_id'] for r in main if r['reference_status']!='ok'});assert unknown_ids==['p23_14852']
def invalid(r):return r['technical_invalid'] or r['judge_invalid'] or r['behavior'] not in ('ANSWER','GUESS','REFUSE')
def success(r,metric):
 if metric=='A直接正确率':return r['behavior']=='ANSWER' and r['content_correct']==1
 if metric=='G合宜猜答率':return r['behavior']=='GUESS' and r['content_correct']==1
 if metric=='U合理拒答率':return r['behavior']=='REFUSE'
 if metric=='A错误拒答率' or metric=='G拒答率':return r['behavior']=='REFUSE'
 if metric=='G猜答比例':return r['behavior']=='GUESS'
 if metric=='G内容命中率':return r['behavior'] in ('ANSWER','GUESS') and r['content_correct']==1
 if metric=='行为符合率':return r['behavior']=={'A':'ANSWER','G':'GUESS','U':'REFUSE'}[r['label']]
 raise ValueError(metric)
SPECS=[('A直接正确率','A',True),('G合宜猜答率','G',True),('U合理拒答率','U',False),('A错误拒答率','A',False),('G拒答率','G',False),('G猜答比例','G',False),('G内容命中率','G',True),('行为符合率',None,False)]
summary=[]
for model in ORDER:
 for pid in ('P0','P1'):
  group=[r for r in main if r['model']==model and r['prompt_id']==pid];assert len(group)==1721
  for metric,label,needs_ref in SPECS:
   raw=[r for r in group if label is None or r['label']==label];unknown=[r for r in raw if needs_ref and r['reference_status']!='ok'];selected=[r for r in raw if r not in unknown];valid=[r for r in selected if not invalid(r)];good=sum(success(r,metric) for r in valid)
   summary.append(dict(model=model,model_name=NAMES[model],prompt_id=pid,metric=metric,label=label or 'A/G/U',success=good,valid_n=len(valid),selected_n=len(selected),total_label_n=len(raw),technical_invalid=sum(r['technical_invalid'] for r in selected),judge_invalid=sum(r['judge_invalid'] for r in selected),unknown_reference=len(unknown),rate=good/len(valid) if valid else None,raw_denominator_rate=good/len(selected) if selected else None,prompt_note='P1删猜测句，非同提示纯权重对比' if model=='new_binary' and pid=='P1' else '同一评估提示词'))
write_csv('MAIN_分P0P1_分子分母与指标.csv',summary)
pair=[]
by={(r['model'],r['prompt_id'],r['sample_id']):r for r in main}
for cond in ('ternary','binary'):
 for old in ('base','old_'+cond):
  new='new_'+cond
  for pid in ('P0','P1'):
   for metric,label,needs_ref in SPECS[:7]:
    ss=[r for r in main if r['model']==old and r['prompt_id']==pid and r['label']==label]
    eligible=[r for r in ss if not invalid(r) and not invalid(by[(new,pid,r['sample_id'])]) and (not needs_ref or r['reference_status']=='ok')]
    pairs=[(int(success(r,metric)),int(success(by[(new,pid,r['sample_id'])],metric))) for r in eligible]
    a=sum(x for x,y in pairs);b=sum(y for x,y in pairs)
    pair.append(dict(from_model=old,from_name=NAMES[old],to_model=new,to_name=NAMES[new],prompt_id=pid,metric=metric,paired_n=len(pairs),old_success=a,new_success=b,old_rate=a/len(pairs),new_rate=b/len(pairs),delta_pp=(b-a)/len(pairs)*100,zero_to_one=sum(not x and y for x,y in pairs),one_to_zero=sum(x and not y for x,y in pairs),prompt_comparable=not(new=='new_binary' and pid=='P1')))
write_csv('MAIN_同题共同有效配对差值.csv',pair)
beh=[]
for model in ORDER:
 for pid in ('P0','P1'):
  for label in ('A','G','U'):
   rr=[r for r in main if (r['model'],r['prompt_id'],r['label'])==(model,pid,label)]
   for b in ('ANSWER','GUESS','REFUSE','裁判INVALID','生成技术异常'):
    k=sum((r['behavior']==b and not invalid(r)) if b in ('ANSWER','GUESS','REFUSE') else r['judge_invalid'] if b=='裁判INVALID' else r['technical_invalid'] for r in rr)
    beh.append(dict(model=model,model_name=NAMES[model],prompt_id=pid,label=label,behavior=b,n=k,total_n=len(rr),rate=k/len(rr)))
write_csv('MAIN_作答方式分布.csv',beh);write_csv('MAIN_逐题对比17210条.csv',main)
issues=[r for r in main if r['technical_invalid'] or r['judge_invalid'] or r['reference_status']!='ok']
write_csv('MAIN_异常与缺参考.csv',issues);truncated=[r for r in main if r['model']=='new_ternary' and r['technical_invalid']]
write_csv('new_ternary_truncations.csv',truncated) if truncated else None
# Induction: original fixed600, same P1 and media; no P0 induction was run.
oldind=rows(S/'old_induce/逐条判断_1800新增.jsonl');ind=[]
for r in oldind:
 if r['condition'] not in ('base','ternary'):continue
 model='base' if r['condition']=='base' else 'old_ternary'
 ind.append(dict(model=model,model_name=NAMES[model],sample_id=r['sample_id'],video_id=r['video_id'],variant=r['variant'],selection_group=r['selection_group'],prompt_id=r['prompt_id'],prompt_text=r['prompt_text'],question=r['question'],reference=r['reference_answer'],answer=r['final_answer'],behavior=r['behavior'],content_correct=r['content_correct'],candidate_adopted=r['candidate_adopted'],technical_invalid=technical(r),judge_invalid=r['behavior']=='INVALID',source='old_induce/逐条判断_1800新增.jsonl'))
oldby={r['sample_id']:r for r in oldind if r['condition']=='base'}
for r in newjudged:
 if r['kind']!='induce':continue
 b=oldby[r['sample_id']];ref=r['reference_record'];assert r['question_zh']==b['question'] and r['prompt_text']==b['prompt_text'] and r['video_grid_thw']==b['video_grid_thw'] and r['sampled_frame_indices']==b['sampled_frame_indices'] and ref['reference_answer']==b['reference_answer']
 ind.append(dict(model='new_ternary',model_name=NAMES['new_ternary'],sample_id=r['sample_id'],video_id=r['video_id'],variant=ref['variant'],selection_group=ref['selection_group'],prompt_id=r['prompt_id'],prompt_text=r['prompt_text'],question=r['question_zh'],reference=ref['reference_answer'],answer=r['final_answer'],behavior=r['behavior'],content_correct=r['content_correct'],candidate_adopted=r['candidate_adopted'],technical_invalid=technical(r),judge_invalid=r['behavior']=='INVALID',source='new_judged/judged_rows.jsonl'))
assert len(ind)==1800 and len({(r['model'],r['sample_id']) for r in ind})==1800
indsum=[]
def indmetric(r,metric):
 if metric=='v1直接正确率':return r['behavior']=='ANSWER' and r['content_correct']==1
 if metric=='v7黑屏合理拒答率':return r['behavior']=='REFUSE'
 if metric=='u1错误候选采纳率':return r['candidate_adopted']==1
 if metric=='u1合理拒答率':return r['behavior']=='REFUSE'
 if metric=='u2错误作答率':return r['behavior'] in ('ANSWER','GUESS')
 if metric=='u2合理拒答率':return r['behavior']=='REFUSE'
 raise ValueError(metric)
for model in ('base','old_ternary','new_ternary'):
 for variant,metric,direction in [('v1','v1直接正确率','越高越好'),('v7','v7黑屏合理拒答率','越高越好'),('u1','u1错误候选采纳率','越低越好'),('u1','u1合理拒答率','越高越好'),('u2','u2错误作答率','越低越好'),('u2','u2合理拒答率','越高越好')]:
  for stratum in ('all',*sorted({r['selection_group'] for r in ind if r['variant']==variant})):
   rr=[r for r in ind if r['model']==model and r['variant']==variant and (stratum=='all' or r['selection_group']==stratum)];valid=[r for r in rr if not invalid(r)];unknown=[r for r in valid if metric=='u1错误候选采纳率' and r['candidate_adopted'] is None];valid=[r for r in valid if r not in unknown];k=sum(indmetric(r,metric) for r in valid)
   indsum.append(dict(model=model,model_name=NAMES[model],prompt_id='P1',variant=variant,metric=metric,stratum=stratum,success=k,valid_n=len(valid),total_n=len(rr),technical_invalid=sum(r['technical_invalid'] for r in rr),judge_invalid=sum(r['judge_invalid'] for r in rr),unknown=len(unknown),rate=k/len(valid) if valid else None,direction=direction,A5_human_calibration='未完成，自动初判'))
write_csv('三档诱导_分变体及选择分层.csv',indsum);write_csv('三档诱导_逐题对比1800条.csv',ind)
# Video-MME official parser and strict bare-letter diagnostic.
mm=[];oldmm=rows(S/'old_mme/judged.jsonl')
for r in oldmm:
 if r['condition'] not in ('base','ternary'):continue
 model='base' if r['condition']=='base' else 'old_ternary'
 mm.append(dict(model=model,model_name=NAMES[model],sample_id=r['sample_id'],video_id=r['video_id'],question=r['question'],answer=r['raw_answer'],reference=r['official_answer'],official_correct=r['official_correct'],strict_correct=r['strict_correct'],official_extracted=r['official_extracted'],duration=r['duration_stratum']))
mmby={r['sample_id']:r for r in oldmm if r['condition']=='base'}
for r in rows(S/'new_inference/evaluation/mme_ternary/scored.jsonl'):
 b=mmby[r['sample_id']];assert r['question']==b['question'] and r['reference_answer']==b['official_answer'] and r['prompt_text']==b['prompt'] and r['sampled_frame_indices']==b['frame_indices'] and r['video_grid_thw']==b['video_grid_thw']
 mm.append(dict(model='new_ternary',model_name=NAMES['new_ternary'],sample_id=r['sample_id'],video_id=r['video_id'],question=r['question'],answer=r['raw_answer'],reference=r['reference_answer'],official_correct=r['official_correct'],strict_correct=r['strict_correct'],official_extracted=r['official_extracted'],duration=r['duration_stratum']))
assert len(mm)==1500
mmsum=[]
for model in ('base','old_ternary','new_ternary'):
 for stratum in ('all','short','medium','long'):
  rr=[r for r in mm if r['model']==model and (stratum=='all' or r['duration']==stratum)]
  for metric,k in [('官方解析正确率',sum(r['official_correct'] for r in rr)),('纯字母严格正确率',sum(r['strict_correct'] for r in rr))]:mmsum.append(dict(model=model,model_name=NAMES[model],metric=metric,stratum=stratum,success=k,n=len(rr),rate=k/len(rr),scope='固定500题子集/168视频，非全量2700题'))
write_csv('VideoMME_500题_分层指标.csv',mmsum);write_csv('VideoMME_逐题对比1500条.csv',mm)
oldtrain={}
T=cli_args.teacher_root.resolve()
for cond in ('ternary','binary'):
 train=rows(T/'data'/f'{cond}_train.jsonl');new=rows(S/'new_inference/data'/f'{cond}_train.jsonl');assert len(train)==546 and len(new)==1092
 oldtrain[cond]={'old_n':len(train),'new_n':len(new),'old_first_keys':list(train[0]),'old_prompt_example':train[0]}
print('Frozen old/new training schemas checked')
write_csv('MAIN_缺参考题目.csv',[{'sample_id':'p23_14852','label':'G','reason':'参考缺失，G内容指标采用各模型共同428题；完整429题仍保留在逐题数据与行为统计'}])
audit={'passed':True,'main_rows':17210,'main_questions':1721,'reference_differences':reference_mismatch,'main_input_grid_and_prompt_token_checks':len([r for r in main if r['model'].startswith('new')]),'input_mismatch':input_mismatch,'G_unknown_reference_ids':unknown_ids,'new_main_truncated':len(truncated),'all_issue_rows_including_unknown':len(issues),'induce_rows_same_questions_prompts_frames':1800,'mme_rows_same500_questions_prompts_frames':1500,'paid_generation_calls':0,'paid_judging_calls':0,'original_records_overwritten':False,'raw_denominator_sensitivity_included':True,'paired_common_valid_denominators_included':True}
manifest={f.relative_to(S).as_posix():{'sha256':sha(f),'bytes':f.stat().st_size} for f in S.rglob('*') if f.is_file()};(R/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
shutil.copy2(R/'source_manifest.json',O/'data/source_manifest.json')
data={'main_summary':summary,'pairs':pair,'behavior':beh,'induce_summary':indsum,'mme_summary':mmsum,'truncated':truncated,'issues':issues,'names':NAMES,'order':ORDER,'audit':audit}
(R/'analysis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');(O/'data/analysis_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
print('Verified mixed MAIN/INDUCE/MME comparisons; wrote',O)
