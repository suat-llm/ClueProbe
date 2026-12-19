import importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class DataTrainingPorts(unittest.TestCase):
 def test_help_has_no_training_or_network_side_effects(self):
  for relative,flag in [('04_supplementary/star/download_star.py','--root'),('04_supplementary/star/prepare_star.py','--root'),('04_supplementary/star/cut_clips.py','--video-root'),('03_training/mixed/launch.py','--execute'),('03_training/supplemental/launch.py','--profile')]:
   r=subprocess.run([sys.executable,str(ROOT/relative),'--help'],capture_output=True,text=True)
   self.assertEqual(r.returncode,0,r.stderr);self.assertIn(flag,r.stdout)
 def test_star_rejects_nonfrozen_official_file(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'raw').mkdir();(p/'raw/STAR_val.json').write_text('[]')
   r=subprocess.run([sys.executable,str(ROOT/'04_supplementary/star/extract_prediction.py'),'--root',d],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertIn('Official source changed',r.stderr);self.assertFalse((p/'raw/prediction_val_compact.json').exists())
 def test_j_profile_rejects_changed_archived_freeze(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'freeze.json').write_text('{}')
   r=subprocess.run([sys.executable,str(ROOT/'03_training/supplemental/launch.py'),'--profile','j6','--root',d,'--model-path',str(p/'model'),'--gpu-index','0'],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertIn('freeze does not match',r.stderr);self.assertFalse((p/'started.json').exists());self.assertFalse((p/'portable_protocol.json').exists())
 def test_mixed_rejects_wrong_gpu_count_before_model_access(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'config.json').write_text('{}')
   r=subprocess.run([sys.executable,str(ROOT/'03_training/mixed/launch.py'),'--mode','train','--root',d,'--model-path',str(p/'model'),'--condition','ternary','--gpus','0'],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertIn('exactly two assigned GPUs',r.stderr);self.assertFalse((p/'runtime').exists());self.assertFalse((p/'training').exists())
 def test_mixed_relative_file_traversal_rejected(self):
  spec=importlib.util.spec_from_file_location('mixed_launch',ROOT/'03_training/mixed/launch.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  with tempfile.TemporaryDirectory() as d:
   for n in ('../outside','/absolute'):
    with self.assertRaises(ValueError):m.safe_file(Path(d),n)
if __name__=='__main__':unittest.main()
