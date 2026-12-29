import tempfile
from pathlib import Path
import subprocess
import unittest
from recovery_tools.resume_failure_aware import marker_counts,retryable,original_worktree

class RecoveryTests(unittest.TestCase):
    def test_count_and_retry(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t); p=out/"full/private"
            h=p/"heads/fold0_seed42";h.mkdir(parents=True);(h/"complete.json").touch()
            q=p/"dev_candidates/busbra/alias";q.mkdir(parents=True)
            before=marker_counts(out)
            (q/"localizer.csv").touch()
            self.assertEqual(marker_counts(out),before)
            (q/"complete.json").touch()
            after=marker_counts(out)
            self.assertEqual(after,dict(heads=1,development_recovery=1,other=0))
            self.assertTrue(retryable(-11,before,after,1,3))
            self.assertFalse(retryable(-11,after,after,1,3))
            self.assertFalse(retryable(-11,before,after,3,3))
            self.assertFalse(retryable(1,before,after,1,3))
    def test_original_commit_worktree_preserves_current_branch(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);repo=base/"repo";repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
            git("init","-q");git("config","user.name","Test");git("config","user.email","test@example.invalid")
            p=repo/"f";p.write_text("original");git("add","f");git("commit","-qm","first")
            original=git("rev-parse","HEAD")
            p.write_text("updated");git("commit","-qam","second")
            later=git("rev-parse","HEAD")
            work=original_worktree(repo,base,original)
            self.assertEqual((work/"f").read_text(),"original")
            self.assertEqual(git("rev-parse","HEAD"),later)
            self.assertEqual(p.read_text(),"updated")

if __name__=="__main__":unittest.main()
