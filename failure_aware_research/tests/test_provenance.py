"""Archive discovery and aggregate snapshot integrity."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from failure_aware_research.provenance import resolve_archive,load_multidomain,MULTI_SHA,SNAPSHOT_SHA

class ProvenanceTests(unittest.TestCase):
    def test_missing_optional_uses_pinned_provenance(self):
        m,n,e=load_multidomain()
        self.assertEqual(n,85794)
        self.assertEqual(m["status"],"complete_locked_external")
        self.assertEqual(e["original_archive_sha256"],MULTI_SHA)
        self.assertEqual(e["snapshot_sha256"],SNAPSHOT_SHA)
        self.assertIn("not_reverified",e["mode"])

    def test_find_matching_renamed_copy(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);expected=root/"results"/"RETURN_multidomain_full.zip"
            expected.parent.mkdir()
            expected.write_bytes(b"wrong")
            real=root/"RETURN_multidomain_full (1).zip";real.write_bytes(b"exact")
            sha=hashlib.sha256(b"exact").hexdigest()
            self.assertEqual(resolve_archive(expected,[root],sha),real.resolve())
            real.unlink()
            self.assertIsNone(resolve_archive(expected,[root],sha,False))
            with self.assertRaises(FileNotFoundError):resolve_archive(expected,[root],sha,True)

    def test_archive_with_wrong_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.zip";p.write_bytes(b"wrong")
            with self.assertRaises(ValueError):load_multidomain(p)

if __name__=="__main__":unittest.main()
