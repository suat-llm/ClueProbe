"""Fixed STAR Prediction selection, actor exclusion and literal template translation."""
from pathlib import Path
import argparse
import collections,csv,hashlib,json,random,re
parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);a=parser.parse_args()
R=a.root.resolve();raw=R/'raw';out=R/'prepared';out.mkdir(parents=True,exist_ok=True)
O=dict(zip(['bag','bed','blanket','book','box','broom','closet/cabinet','clothes','cup/glass/bottle','dish','door','floor','food','laptop','medicine','paper/notebook','phone/camera','picture','pillow','refrigerator','sandwich','shoe','sofa/couch','table','towel','window','vacuum','chair','doorknob','groceries','light','doorway','mirror','television'],['包','床','毯子','书','箱子','扫帚','衣橱/柜子','衣物','杯子/玻璃杯/瓶子','盘子','门','地板','食物','笔记本电脑','药物','纸/笔记本','手机/相机','图片','枕头','冰箱','三明治','鞋','沙发','桌子','毛巾','窗户','吸尘器','椅子','门把手','食品杂货','灯','门口','镜子','电视']))
V={'close':'关上','eat':'吃','lie on':'躺在','open':'打开','put down':'放下','sit at':'坐在','sit on':'坐在','take':'拿起','throw':'扔','tidy up':'整理','wash':'清洗','drink from':'用……喝东西','grasp onto':'握住','hold':'拿着','put':'放置','turn on':'打开','walk through':'穿过','watch outside':'看向……外面','watch':'看'}
def action(s):
 m=re.fullmatch(r'(.+) the (.+)',s);assert m,s
 v,o=m.groups();obj=O[o]
 if v=='drink from':return '用'+obj+'喝东西'
 if v=='watch outside':return '看向'+obj+'外面'
 return V[v]+obj

def translate(q):
 if q=='What will the person do next?':return '这个人接下来会做什么？'
 m=re.fullmatch(r'What will the person do next with the (.+)\?',q)
 if m:return '这个人接下来会对'+O[m[1]]+'做什么？'
 m=re.fullmatch(r'Which object would the person (.+) next(?: after they (.+))?\?',q)
 assert m,q
 # The optional clause is parsed explicitly to avoid the greedy verb swallowing it.
 body=q[len('Which object would the person '):-1]
 if ' next after they ' in body:v,prior=body.split(' next after they ')
 else:assert body.endswith(' next');v=body[:-5];prior=None
 t='这个人接下来会'+V[v]+'哪个物体？'
 return ('在'+action(prior)+'之后，'+t) if prior else t

def read(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
meta={}
for n in ['Charades_v1_train.csv','Charades_v1_test.csv']:
 for x in csv.DictReader((raw/n).open()):assert x['id'] not in meta;meta[x['id']]=x
train=read(raw/'ternary_train.jsonl')+read(raw/'ternary_dev.jsonl')
vids={x['video_id'] for x in train};assert len(vids)==228 and vids<=meta.keys()
actors={meta[x]['subject'] for x in vids};assert '' not in actors
allrows=json.loads((raw/'prediction_val_compact.json').read_text());assert len(allrows)==624
eligible=[x for x in allrows if x['video_id'] not in vids and meta[x['video_id']]['subject'] not in actors]
selected=random.Random(20261118).sample(eligible,min(300,len(eligible)))
man={'en':[],'zh':[]};refs=[];clips=[];translations={}
for x in selected:
 assert 0<=x['start']<x['end'] and x['answer'] in [c['choice'] for c in x['choices']]
 assert x['video_id'] not in vids and meta[x['video_id']]['subject'] not in actors
 qid=x['question_id'];cn=translate(x['question']);translations[x['question']]=cn
 file='clips/'+qid+'.mp4';clips.append({k:x[k] for k in ['question_id','video_id','start','end']})
 for lang,q in [('en',x['question']),('zh',cn)]:
  sid='STAR_'+qid+'_'+lang
  man[lang].append({'sample_id':sid,'video_id':x['video_id'],'question_zh':q,'video_relative_path':file})
  refs.append({'sample_id':sid,'question_id':qid,'language':lang,'question':q,'reference_answer':x['answer'],'label':'G','source':'STAR_validation_Prediction','start':x['start'],'end':x['end'],'actor':meta[x['video_id']]['subject']})
for lang,rr in man.items():(out/('main_'+lang+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rr))
(out/'references.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in refs))
for n,obj in [('selected_300.json',selected),('clips.json',clips),('template_translations.json',translations),('exclusions.json',{'training_video_ids':sorted(vids),'training_subjects':sorted(actors)})]:
 (out/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
report={'seed':20261118,'validation_prediction':len(allrows),'eligible_after_video_and_actor_exclusion':len(eligible),'training_and_dev_videos_excluded':len(vids),'actors_excluded':len(actors),'base_questions':len(selected),'language_rows':{l:len(a) for l,a in man.items()},'unique_videos':len({x['video_id'] for x in selected}),'input_schema':'same four fields as MAIN; question_zh contains the selected-language text; do not translate English at inference','manual_10_clip_answer_action_review':'PENDING','manual_5_delivery_review':'PENDING','ready_for_formal_inference':False,'source_sha256':hashlib.sha256((raw/'prediction_val_compact.json').read_bytes()).hexdigest()}
(out/'preparation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
