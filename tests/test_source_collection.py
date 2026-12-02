import importlib.util,json,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def module():
 spec=importlib.util.spec_from_file_location('collect_stats_source',ROOT/'tools/collect_statistics_sources.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class SourceCollection(unittest.TestCase):
 def test_collection_is_static_and_excludes_noncode_credentials_and_symlinks(self):
  m=module()
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);root=p/'workspace';root.mkdir();entry=root/m.ENTRIES['main_text'];entry.parent.mkdir(parents=True)
   entry.write_text("raise RuntimeError('This source must not be executed')\n")
   (entry.parent/'helper.py').write_text('VALUE=1\n');(entry.parent/'raw.jsonl').write_text('private result\n')
   (entry.parent/'bad.py').write_text('KEY='+repr('sk-'+'x'*32)+'\n')
   outside=p/'outside.py';outside.write_text('PRIVATE=1\n');(entry.parent/'link.py').symlink_to(outside)
   out=p/'package';r=m.collect(root,out)
   self.assertIn(m.ENTRIES['main_text'],r['files']);self.assertEqual(len(r['files']),2)
   self.assertEqual(len(r['withheld']),2);self.assertTrue(r['missing_entrypoints']);self.assertFalse(r['collected_code_executed'])
   self.assertFalse(list((out/'sources').rglob('*.jsonl')))
   self.assertEqual((out/'sources'/m.ENTRIES['main_text']).read_bytes(),entry.read_bytes())
 def test_collection_rejects_source_overwrite_and_path_escape(self):
  m=module()
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);root=p/'workspace';root.mkdir()
   with self.assertRaises(ValueError):m.collect(root,root/'out')
   with self.assertRaises(ValueError):m.collect(root,p/'out',['../escape'])
if __name__=='__main__':unittest.main()
