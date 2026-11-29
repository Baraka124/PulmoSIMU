import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException
import hosted_release as r

class Release(unittest.TestCase):
    def test_retry_preserves_model_and_hash_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            case=Path(d)
            info={"sha256":"a"*64}
            req={"normalized_sha256":"a"*64,"model_manifest_sha256":"b"*64}
            state={"state":"ANATOMY_FAILED","reason":"EXECUTION_TIMEOUT","anatomy_request":req,"manual_retries":1}
            receipt={"source":{"sha256":"c"*64}}
            with patch.object(r.w,"status",return_value=state),patch.object(r.w,"read",return_value=receipt),patch.object(r.w,"verify_source"),patch.object(r.w,"verify_output",return_value=info),patch.object(r.a,"enabled",return_value=True),patch.object(r.hosted_model,"readiness",return_value={"manifest_sha256":"b"*64}):
                result=r.retry_anatomy(case,"a"*64)
                self.assertEqual(result["manual_retries"],2)
                self.assertEqual(result["anatomy_request"],req)
                for digest in ("d"*64,"a"*64):
                    if digest=="a"*64: state["manual_retries"]=2
                    with self.assertRaises(HTTPException): r.retry_anatomy(case,digest)
    def test_evidence_unprocessed_case(self):
        with tempfile.TemporaryDirectory() as d:
            case=Path(d)
            receipt={"source":{"sha256":"c"*64,"bytes":100}}
            with patch.object(r.w,"read",return_value=receipt),patch.object(r.w,"verify_source"),patch.object(r.w,"status",return_value={"state":"RECEIVED_UNVALIDATED"}),patch.object(r.hosted_model,"readiness",return_value={"ready":False}):
                out=r.evidence(case)
                self.assertEqual(out["source"],receipt["source"])
                self.assertEqual(out["assets"],[])
                self.assertFalse(out["clinical_navigation_allowed"])
                self.assertIsNone(out["normalized"])

if __name__=="__main__": unittest.main()
