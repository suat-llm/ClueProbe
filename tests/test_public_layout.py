"""Offline checks for the public checkout and its walkthrough."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import get_answers


class PublicLayout(unittest.TestCase):
    def test_runner_paths(self):
        for name, relative in get_answers.ENTRIES.items():
            with self.subTest(runner=name):
                path = ROOT / relative
                self.assertTrue(path.is_file(), relative)
                self.assertIn(ROOT, path.resolve().parents)

    def test_local_links(self):
        pages = list((ROOT / 'docs').glob('*.md'))
        for folder in ('', 'datasets', 'results', '02_ladder_induce/closed_api'):
            pages.append(ROOT / folder / 'README.md')
        for page in pages:
            for link in re.findall(r'\]\(([^)]+)\)', page.read_text(encoding='utf8')):
                target = link.split('#')[0]
                if target and '://' not in target:
                    self.assertTrue((page.parent / target).exists(), (page, target))

    def test_walkthrough_syntax(self):
        blocks = re.findall(r'```bash\n(.*?)```', (ROOT/'README.md').read_text(), re.S)
        self.assertTrue(blocks)
        for block in blocks:
            subprocess.run(['bash', '-n'], input=block, text=True, check=True)
