import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resume_whu_download import download_with_backoff, retry_delay

class Limit(Exception):
    def __init__(self,status,wait=""):
        self.response=SimpleNamespace(status_code=status,headers={"Retry-After":wait})

class DownloadTests(unittest.TestCase):
    def test_rate_limit_waits_and_preserves_kwargs(self):
        calls=[];sleeps=[]
        def fn(**kwargs):
            calls.append(kwargs)
            if len(calls)==1:raise Limit(429,"420")
            return "snapshot"
        k=dict(revision="fixed",token=True,max_workers=1)
        self.assertEqual(download_with_backoff(fn,k,sleep=sleeps.append),"snapshot")
        self.assertEqual(calls,[k,k]);self.assertEqual(sleeps,[425])
    def test_other_failure_not_retried(self):
        calls=[]
        def fn(**kwargs):
            calls.append(1);raise Limit(403)
        with self.assertRaises(Limit):download_with_backoff(fn,{},sleep=lambda x:None)
        self.assertEqual(len(calls),1)
    def test_bounded_rate_limit(self):
        calls=[]
        def fn(**kwargs):
            calls.append(1);raise Limit(429)
        with self.assertRaises(Limit):download_with_backoff(fn,{},sleep=lambda x:None)
        self.assertEqual(len(calls),3)

if __name__=="__main__":unittest.main()
