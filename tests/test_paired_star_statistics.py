import importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def load(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/'06_statistics'/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class PairedStarStatistics(unittest.TestCase):
 def test_offline_dispatch_help(self):
  for workflow,flag in [('paired','--pairs-csv'),('star','--replacement-raw')]:
   r=subprocess.run([sys.executable,str(ROOT/'scripts/calculate.py'),'--workflow',workflow,'--help'],capture_output=True,text=True)
   self.assertEqual(r.returncode,0,r.stderr);self.assertIn(flag,r.stdout)
 def test_content_missing_reference_is_excluded_but_refusal_behavior_remains(self):
  m=load('paired_contract','reproduce_paired.py')
  r=dict(label='G',st='judged',b='REFUSE',ref='missing',c=None,axis='SP',scope='CL',fac='ego4d',v='synthetic-video')
  self.assertIsNone(m.vector(r,'G-Hit'));self.assertEqual(list(m.vector(r,'G-FR')),[1,1]);self.assertIsNotNone(m.vector(r,'ES'))
  r.update(ref='ok',b='GUESS',c=None);self.assertIsNone(m.vector(r,'G-Appr'))
 def test_es_and_paired_cluster_sampling_are_deterministic(self):
  m=load('paired_math','reproduce_paired.py');perfect=np.eye(3).reshape(-1)
  self.assertAlmostEqual(m.scalar(perfect,'ES'),100)
  left={str(i):dict(label='A',st='judged',b='ANSWER',ref='ok',c=0,axis='SP',scope='CL',fac='charades',v='v'+str(i//2)) for i in range(8)}
  right={k:dict(v,c=1) for k,v in left.items()}
  a=m.paired(left,right,'A-Acc',{});b=m.paired(left,right,'A-Acc',{})
  self.assertEqual(a,b);self.assertEqual(a['videos'],4);self.assertEqual(a['n'],8);self.assertEqual((a['delta'],a['lo'],a['hi']),(100,100,100))
 def test_star_counts_use_valid_behavior_denominators_and_explicit_content_rule(self):
  m=load('star_math','reproduce_star.py');records=[]
  for model in m.MODELS:
   for language in m.LANGUAGES:
    for i in range(300):
     b='INVALID' if i==0 else 'GUESS'
     records.append(dict(job_id=model+'.STAR_Q'+str(i)+'_'+language,question_id='Q'+str(i),model=model,language=language,judge_label='G',content_rule='A_core_agreement',behavior=b,content_correct=None if b=='INVALID' else 1,reference_answer='synthetic',finish_reason='eos'))
  g=m.summarize(records)[0];self.assertEqual(g['total'],300);self.assertEqual(g['valid'],299);self.assertEqual(g['rates']['appropr'],1)
  with self.assertRaises(ValueError):m.summarize(records+[records[0]])
  records[1]['content_correct']=True
  with self.assertRaises(ValueError):m.summarize(records)

class Y4Coverage(unittest.TestCase):
 def fixture(self):
  p=dict(request_id='synthetic',exp='INDUCE',sample_id='synthetic',variant='v0',model_tag='Qwen3-VL-8B-Thinking',prompt_id='P0',input_mode='video',question='Synthetic?',reference_record={'question':'Synthetic?'},final_answer='Synthetic answer',inference_status='ok',finish_reason='eos',judge_status='pending',judge_protocol='synthetic-protocol',judge_stage_keys={'behavior':'b','content':'c'})
  j={k:p[k] for k in ('request_id','exp','sample_id','variant','model_tag','prompt_id','input_mode','final_answer','judge_protocol','judge_stage_keys')}
  j['stage_results']={'behavior':{'reason':'synthetic','behavior':'REFUSE','candidate':None}}
  a=dict(state='complete',verified=True,input_rows=1,judged=1,invalid_retry4096=1,invalid_INDUCE=1,invalid_LADDER=0,protocol='synthetic-protocol')
  return p,j,a,[{'request_id':'excluded','exp':'INDUCE'}]
 def test_completion_coverage_and_content_skip_match_original_verifier(self):
  m=load('y4_coverage','reproduce_y4_coverage.py');p,j,a,invalid=self.fixture()
  self.assertEqual(m.verify([p],[j],a,invalid),[dict(prompt_id='P0',input_mode='video',input=1,judged=1,pending=0)])
  with self.assertRaises(ValueError):m.verify([p],[j,j],a,invalid)
  j['final_answer']='Changed'
  with self.assertRaises(ValueError):m.verify([p],[j],a,invalid)

if __name__=='__main__':unittest.main()
