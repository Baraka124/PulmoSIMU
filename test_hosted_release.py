import json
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
            info={"sha256":"a"*64,"intensity_range":[-1024,2011]}
            req={"normalized_sha256":"a"*64,"model_manifest_sha256":"b"*64}
            state={"state":"ANATOMY_FAILED","reason":"EXECUTION_TIMEOUT","anatomy_request":req,"manual_retries":1}
            receipt={"source":{"sha256":"c"*64}}
            with patch.object(r.w,"status",return_value=state),patch.object(r.w,"read",return_value=receipt),patch.object(r.w,"verify_source"),patch.object(r.w,"verify_output",return_value=info),patch.object(r.a,"enabled",return_value=True),patch.object(r.hosted_model,"readiness",return_value={"manifest_sha256":"b"*64}):
                result=r.retry_anatomy(case,"a"*64)
                self.assertEqual(result["manual_retries"],2)
                self.assertEqual(result["anatomy_request"],req)
                # A legacy failed label map must not consume another retry.
                info["intensity_range"]=[0,2]
                with self.assertRaises(HTTPException) as blocked: r.retry_anatomy(case,"a"*64)
                self.assertEqual(blocked.exception.status_code,422)
                self.assertEqual(json.loads((case/"workflow.json").read_text())["manual_retries"],2)
                info["intensity_range"]=[-1024,2011]
                for digest in ("d"*64,"a"*64):
                    if digest=="a"*64: state["manual_retries"]=2
                    with self.assertRaises(HTTPException): r.retry_anatomy(case,digest)
    def test_worker_failure_records_preflight_stage(self):
        with tempfile.TemporaryDirectory() as d:
            case=Path(d)
            state={"state":"ANATOMY_QUEUED","source_sha256":"c"*64,"normalized":{},"anatomy_request":{}}
            with patch.object(r.a,"provider",return_value=(None,None,None)),patch.object(r.w,"status",return_value=state),patch.object(r.w,"read",return_value={}),patch.object(r.w,"verify_source",side_effect=ValueError("private path")),patch.object(r.w,"transition") as transition:
                r.a.run_case(case)
                self.assertEqual(transition.call_args.args[1],"ANATOMY_FAILED")
                self.assertEqual(transition.call_args.kwargs["failed_stage"],"PREFLIGHT")
                self.assertEqual(transition.call_args.kwargs["reason"],"INTEGRITY_OR_STORAGE_FAILURE")
                self.assertNotIn("private path",str(transition.call_args))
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
