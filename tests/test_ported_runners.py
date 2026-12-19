import importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class PortedRunners(unittest.TestCase):
 def test_cli_help_does_not_require_gpu_packages(self):
  for runner,flag in [('thinking-induce','--validate-only'),('llava-repaired','--llava-repo'),('train-teacher608','--evidence-root')]:
   p=subprocess.run([sys.executable,str(ROOT/'scripts/get_answers.py'),'--runner',runner,'--help'],capture_output=True,text=True)
   self.assertEqual(p.returncode,0,p.stderr);self.assertIn(flag,p.stdout)
 def test_llava_rejects_unverified_upstream_before_output(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);run=p/'run';(run/'data').mkdir(parents=True);(p/'checkpoint').mkdir();(p/'upstream/llava').mkdir(parents=True)
   (p/'checkpoint/config.json').write_text('{}');(p/'checkpoint/model.safetensors.index.json').write_text(json.dumps({'weight_map':{'dummy':'dummy.safetensors'}}));(p/'checkpoint/dummy.safetensors').write_bytes(b'synthetic')
   row=dict(exp='INDUCE',sample_id='synthetic',item=None,variant='v0',question='Synthetic?',video_file=None,prompt_id='P0',input_mode='none')
   (run/'data/inference_jobs.jsonl').write_text(json.dumps(row)+'\n')
   args=['--root',str(run),'--model-path',str(p/'checkpoint'),'--llava-repo',str(p/'upstream'),'--gpu-index','0','--validate-only']
   r=subprocess.run([sys.executable,str(ROOT/'02_ladder_induce/llava_repaired/run_llava.py'),*args],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertFalse((run/'results').exists());self.assertFalse((run/'STOP.json').exists())
 def test_training_missing_evidence_fails_before_gpu_or_outputs(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=['--run-root',str(p/'run'),'--evidence-root',str(p/'evidence'),'--config',str(ROOT/'configs/teacher608.json'),'--model-path',str(p/'checkpoint'),'--video-dir',str(p/'videos'),'--gpu-index','0','--validate-only']
   r=subprocess.run([sys.executable,str(ROOT/'03_training/train_teacher608.py'),*args],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertIn('Missing required evidence/input',r.stderr);self.assertFalse((p/'run').exists())
 def test_thinking_record_protocol_and_termination_validation(self):
  # Isolated process avoids module-name collisions among archived runner cores.
  code="""
import sys
sys.path.insert(0,sys.argv[1])
import run_thinking as m
j=dict(exp='INDUCE',sample_id='synthetic',item=None,variant='v0',question='Q?',video_file=None,prompt_id='P0',input_mode='none')
r=dict(j,request_id=m.rid(j),model_tag=m.TAG,model_version='Qwen/'+m.TAG+'@'+m.REV,protocol_sha256='synthetic-protocol',max_new_tokens=2048,prompt_text=m.PROMPTS['P0'].format(question='Q?'),generated_token_ids=[100,151645],output_tokens=2,input_tokens=1,finish_reason='eos',raw_answer='reason</think>answer',latency_s=1.0,elapsed_seconds=1.0,num_frames=None,sampled_frame_indices=None,video_grid_thw=None)
r['thinking'],r['final_answer'],r['inference_status'],r['response_status']=m.core.split_decoded(r['raw_answer'],True,False)
m.validate_record(r,j,'synthetic-protocol',{151645})
r['protocol_sha256']='changed'
try:m.validate_record(r,j,'synthetic-protocol',{151645})
except ValueError:pass
else:raise AssertionError('changed protocol accepted')
r['protocol_sha256']='synthetic-protocol';r['generated_token_ids']=[100];r['output_tokens']=1;r['finish_reason']='other'
try:m.validate_record(r,j,'synthetic-protocol',{151645})
except ValueError:pass
else:raise AssertionError('unknown termination accepted')
"""
  r=subprocess.run([sys.executable,'-c',code,str(ROOT/'02_ladder_induce/thinking')],capture_output=True,text=True)
  self.assertEqual(r.returncode,0,r.stderr)
if __name__=='__main__':unittest.main()
