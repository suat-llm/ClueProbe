import hashlib,importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
class FinalStatisticsTests(unittest.TestCase):
 def test_dispatch_exposes_report_instead_of_conflicting_workflow(self):
  r=subprocess.run([sys.executable,str(ROOT/'scripts/calculate.py'),'--workflow','final','--help'],capture_output=True,text=True)
  self.assertEqual(r.returncode,0,r.stderr)
  for flag in ('--report','--bundle-root','--output-dir','--validate-only'):self.assertIn(flag,r.stdout)
 def test_changed_bundle_manifest_stops_before_output(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);bundle=p/'bundle';bundle.mkdir();(bundle/'SHA256SUMS.json').write_text('{}')
   r=subprocess.run([sys.executable,str(ROOT/'scripts/calculate.py'),'--workflow','final','--report','mixed','--bundle-root',str(bundle),'--output-dir',str(p/'out')],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertIn('manifest changed',r.stderr);self.assertFalse((p/'out').exists())
 def test_port_hashes_match_source_manifest(self):
  for row in json.loads((ROOT/'metadata/final_statistics_ports.json').read_text())['ports']:
   with self.subTest(path=row['target']):self.assertEqual(hashlib.sha256((ROOT/row['target']).read_bytes()).hexdigest(),row['published_sha256'])
 def test_teacher_unknown_answer_is_not_silently_scored_incorrect(self):
  m=load('teacher_metrics',ROOT/'06_statistics/final/metric_protocol.py')
  refs={'a':{'label':'A'},'b':{'label':'A'},'g':{'label':'G'},'u':{'label':'U'},'bad':{'label':'A'}}
  def row(s,behavior,content,status='ok'):return dict(sample_id=s,behavior=behavior,content_correct=content,content_status=status,judge_error=False,latency_s=1)
  rows=[row('a','ANSWER',None,'missing_reference'),row('b','REFUSE',None),row('g','GUESS',1),row('u','REFUSE',None),row('bad','INVALID',None)]
  out=m.summarize(rows,refs)
  self.assertEqual((out['raw_n'],out['valid_n'],out['invalid_n']),(5,4,1))
  self.assertIsNone(out['A_acc']);self.assertIsNone(out['A_acc_ci_low']);self.assertEqual(out['A_acc_unknown'],1)
  self.assertEqual(out['A_false_refusal'],0.5);self.assertEqual(out['G_appr'],1);self.assertEqual(out['U_refusal'],1)
if __name__=='__main__':unittest.main()
