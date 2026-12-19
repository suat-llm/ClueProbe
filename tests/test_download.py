import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from download import install


class Downloads(unittest.TestCase):
    def test_verified_reuse_and_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / 'example'
            src.write_bytes(b'example')
            sha = hashlib.sha256(b'example').hexdigest()
            install(root, 'new/file', sha, lambda _: src)
            install(root, 'new/file', sha, self.fail)
            with self.assertRaises(ValueError):
                install(root, 'new/file', 'bad', self.fail)
            self.assertEqual((root / 'new/file').read_bytes(), b'example')

    def test_bad_download_and_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                install(root, 'bad', 'bad', lambda _: __file__)
            self.assertFalse((root / 'bad').exists())
            with self.assertRaises(ValueError):
                install(root, '../outside', 'bad', self.fail)
