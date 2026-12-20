"""Bounded receipt tests: invented byte headers only, no patient data."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from uuid import uuid4
from starlette.datastructures import Headers
from fastapi import HTTPException
import hosted_cases as c

class FakeRequest:
    def __init__(self, data, length=None, attestation="deidentified-research-only"):
        self.data=data
        self.headers=Headers({"content-type":"application/octet-stream",
            "content-length":str(len(data) if length is None else length),
            "x-pulmo-research-attestation":attestation,"x-pulmo-ct-quantity":"HU"})
    async def stream(self):
        for i in range(0,len(self.data),31):
            yield self.data[i:i+31]

class Intake(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.owner=str(uuid4())
        self.other=str(uuid4())
        self.raw=b"\x00"*344+b"n+1\x00"+b"\x00"*4

    async def test_receipt_and_isolation(self):
        first=await c.receive(FakeRequest(self.raw),self.owner,self.root)
        second=await c.receive(FakeRequest(self.raw),self.owner,self.root)
        self.assertNotEqual(first["case_id"],second["case_id"])
        self.assertEqual(first["source"]["sha256"],hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(first["state"],"RECEIVED_UNVALIDATED")
        self.assertFalse(first["deidentification_certified"])
        self.assertEqual(c.read_receipt(self.root,self.owner,first["case_id"]),first)
        self.assertEqual((self.root/self.owner/first["case_id"]/"source.bin").read_bytes(),self.raw)
        self.assertEqual(len(c.list_receipts(self.root,self.owner)),2)
        self.assertEqual(c.list_receipts(self.root,self.other),[])
        with self.assertRaises(HTTPException) as e:
            c.read_receipt(self.root,self.other,first["case_id"])
        self.assertEqual(e.exception.status_code,404)

    async def test_rejection_and_cleanup(self):
        for req,code in [(FakeRequest(b"junk"),415),(FakeRequest(self.raw,length=10),413),
                         (FakeRequest(self.raw,length=len(self.raw)+1),400),
                         (FakeRequest(self.raw,length=c.MAX_BYTES+1),413),
                         (FakeRequest(self.raw,attestation=""),400)]:
            with self.assertRaises(HTTPException) as e:
                await c.receive(req,self.owner,self.root)
            self.assertEqual(e.exception.status_code,code)
        self.assertEqual(c.list_receipts(self.root,self.owner),[])
        self.assertFalse(list(self.root.rglob(".partial-*")))

    async def test_lock_and_quota(self):
        fd=c.acquire(self.root)
        try:
            with self.assertRaises(HTTPException) as e:
                await c.receive(FakeRequest(self.raw),self.owner,self.root)
            self.assertEqual(e.exception.status_code,429)
        finally:
            import os
            os.close(fd)
        with patch.object(c,"TOTAL_BYTES",1):
            with self.assertRaises(HTTPException) as e:
                await c.receive(FakeRequest(self.raw),self.owner,self.root)
            self.assertEqual(e.exception.status_code,507)

    def test_auth(self):
        cfg=("https://example.supabase.co","public",{self.owner},self.root)
        with self.assertRaises(HTTPException) as e:
            c.authenticate("",cfg)
        self.assertEqual(e.exception.status_code,401)
        for uid,anonymous,ok in [(self.owner,False,True),(self.other,False,False),(self.owner,True,False)]:
            response=MagicMock()
            response.__enter__.return_value.read.return_value=json.dumps({"id":uid,"is_anonymous":anonymous}).encode()
            with patch.object(c,"build_opener") as opener:
                opener.return_value.open.return_value=response
                if ok:
                    self.assertEqual(c.authenticate("Bearer signed.token.value",cfg),self.owner)
                else:
                    with self.assertRaises(HTTPException) as e:
                        c.authenticate("Bearer signed.token.value",cfg)
                    self.assertEqual(e.exception.status_code,403)

    def test_explicit_single_user_configuration(self):
        env={"PULMO_RESEARCH_INGESTION":"1","PULMO_AUTH_URL":"https://example.supabase.co",
             "PULMO_AUTH_PUBLIC_KEY":"public","PULMO_RESEARCH_USER_IDS":self.owner}
        with patch.dict("os.environ",env,clear=True), patch.object(c,"root_path",return_value=self.root):
            cfg=c.config()
            self.assertEqual(cfg[2],{self.owner})
            with self.assertRaises(HTTPException) as e:
                c.authenticate(None,cfg)
            self.assertEqual(e.exception.status_code,401)
        with patch.dict("os.environ",{**env,"PULMO_RESEARCH_USER_IDS":""},clear=True):
            self.assertIsNone(c.config())

    def test_disabled_by_default(self):
        with patch.dict("os.environ",{},clear=True):
            self.assertIsNone(c.config())

class Lifecycle(unittest.TestCase):
    def setUp(self):
        import hosted_experiments as e
        import hosted_workflow as w
        self.e=e;self.w=w
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.uid=str(uuid4());self.other=str(uuid4())
        self.cid=str(uuid4());self.case=self.root/self.uid/self.cid;self.case.mkdir(parents=True)
        self.w.atomic(self.case/"receipt.json",{"schema":"pulmo.case-receipt/1","case_id":self.cid,"received_at":"2025-01-01T00:00:00+00:00","source":{}})
        (self.case/"source.bin").write_bytes(b"synthetic")
        self.w.transition(self.case,"ANATOMY_REVIEW_PENDING")
    def job(self,mode,parent=None,state="QUEUED",created=None):
        req={"schema":"pulmo.hosted-experiment-request/1","mode":mode,"parent_experiment_id":parent,"parameters":{}}
        job=self.case/"experiments"/self.e.digest(req);job.mkdir(parents=True)
        self.w.atomic(job/"request.json",req)
        self.e.set_state(job,state,**({"created_at":created} if created else {}))
        (job/"synthetic.bin").write_bytes(b"fixture")
        return job
    def test_dated_history_and_leaf_protection(self):
        parent=self.job("coupled_respiration",state="RESULT_REVIEW_PENDING",created="2025-01-01T00:00:00+00:00")
        child=self.job("cardiopulmonary",parent.name,state="FAILED",created="2025-01-02T00:00:00+00:00")
        rows=self.e.list_jobs(self.case)
        self.assertEqual([x["experiment_id"] for x in rows],[child.name,parent.name])
        self.assertEqual(rows[1]["dependent_experiment_ids"],[child.name])
        self.assertEqual(rows[0]["mode"],"cardiopulmonary")
        with self.assertRaises(HTTPException) as exc:self.e.delete_experiment(self.case,parent.name)
        self.assertEqual(exc.exception.detail["code"],"EXPERIMENT_HAS_DEPENDENTS")
        self.assertTrue(self.e.delete_experiment(self.case,child.name)["deleted"])
        self.assertTrue(parent.exists());self.assertEqual(self.e.list_jobs(self.case)[0]["dependent_experiment_ids"],[])
        self.assertTrue(self.e.delete_experiment(self.case,parent.name)["deleted"])
        self.assertTrue((self.case/"source.bin").exists());self.assertEqual(self.e.list_jobs(self.case),[])
    def test_legacy_and_active(self):
        job=self.job("coupled_respiration",state="RUNNING")
        v=self.e.list_jobs(self.case)[0]
        self.assertEqual(v["created_at_source"],"REQUEST_FILE_MTIME")
        with self.assertRaises(HTTPException) as exc:self.e.delete_experiment(self.case,job.name)
        self.assertEqual(exc.exception.detail["code"],"EXPERIMENT_PROCESSING")
        with self.assertRaises(HTTPException) as exc:c.delete_case(self.root,self.uid,self.cid)
        self.assertEqual(exc.exception.detail["code"],"CASE_PROCESSING")
        self.e.set_state(job,"QUEUED")
        self.assertTrue(self.e.delete_experiment(self.case,job.name)["deleted"])
    def test_atomic_withdrawal_and_cleanup_recovery(self):
        job=self.job("coupled_respiration")
        with patch.object(c.shutil,"rmtree",side_effect=OSError("simulated failure")):
            result=self.e.delete_experiment(self.case,job.name)
        self.assertTrue(result["cleanup_pending"]);self.assertFalse(job.exists())
        self.assertEqual(self.e.list_jobs(self.case),[])
        tombstones=list((self.case/"experiments").glob(".deleted-experiment-*"))
        self.assertEqual(len(tombstones),1)
        c.cleanup_deleted(self.case/"experiments")
        self.assertFalse(tombstones[0].exists());self.assertTrue(self.case.exists())
    def test_http_owner_confirmation_lock_and_cors(self):
        import os
        import socket, threading, time, urllib.request, urllib.error
        from types import SimpleNamespace
        import uvicorn
        from server import app
        app.state.runtime={"ready":True}
        parent=self.job("coupled_respiration",state="RESULT_REVIEW_PENDING")
        child=self.job("cardiopulmonary",parent.name,state="QUEUED")
        # Standard-library HTTP client against the real ASGI routes; no optional
        # HTTPX/TestClient dependency in the production scientific container.
        listener=socket.socket()
        listener.bind(("127.0.0.1",0));listener.listen(32)
        address="http://127.0.0.1:"+str(listener.getsockname()[1])
        service=uvicorn.Server(uvicorn.Config(app,lifespan="off",log_level="error"))
        worker=threading.Thread(target=service.run,kwargs={"sockets":[listener]},daemon=True);worker.start()
        def shutdown():
            service.should_exit=True
            worker.join(timeout=5)
            listener.close()
        self.addCleanup(shutdown)
        for _ in range(100):
            if service.started:break
            time.sleep(.02)
        self.assertTrue(service.started)
        def request(method,path,headers):
            req=urllib.request.Request(address+path,method=method,headers=headers)
            try: response=urllib.request.urlopen(req,timeout=10)
            except urllib.error.HTTPError as error:response=error
            with response:
                raw=response.read()
                return SimpleNamespace(status_code=response.code,headers=response.headers,json=lambda:json.loads(raw))
        client=SimpleNamespace(**{x.lower():(lambda path,headers,m=x:request(m,path,headers)) for x in ("GET","DELETE","OPTIONS")})
        base="/v1/cases/"+self.cid
        def auth(header,cfg):
            if header=="Bearer owner":return self.uid
            if header=="Bearer other":return self.other
            c.fail(401,"AUTH_REQUIRED")
        owner={"Authorization":"Bearer owner"};other={"Authorization":"Bearer other"}
        child_header={**owner,"X-Pulmo-Delete-Confirmation":"experiment:"+child.name}
        case_header={**owner,"X-Pulmo-Delete-Confirmation":"case:"+self.cid}
        with patch.object(c,"config",return_value=("x","y",{self.uid,self.other},self.root)),patch.object(c,"authenticate",side_effect=auth):
            pre=client.options(base,headers={"Origin":"https://pulmosimu.vercel.app","Access-Control-Request-Method":"DELETE","Access-Control-Request-Headers":"authorization,x-pulmo-delete-confirmation"})
            self.assertEqual(pre.status_code,200);self.assertIn("DELETE",pre.headers["access-control-allow-methods"])
            route=base+"/network-context/"+"a"*64
            pre=client.options(route,headers={"Origin":"https://pulmosimu.vercel.app","Access-Control-Request-Method":"GET","Access-Control-Request-Headers":"authorization,x-pulmo-atlas-sha256"})
            self.assertEqual(pre.status_code,200)
            self.assertEqual(client.get(route,headers={}).status_code,401)
            self.assertEqual(client.get(route,headers={**other,"X-Pulmo-Atlas-Sha256":"b"*64}).status_code,404)
            self.assertEqual(client.delete(base,headers=owner).status_code,400)
            self.assertEqual(client.delete(base,headers={"X-Pulmo-Delete-Confirmation":"case:"+self.cid}).status_code,401)
            self.assertEqual(client.delete(base,headers={**other,"X-Pulmo-Delete-Confirmation":"case:"+self.cid}).status_code,404)
            self.assertEqual(client.delete(base+"/experiments/"+child.name,headers={**other,"X-Pulmo-Delete-Confirmation":"experiment:"+child.name}).status_code,404)
            self.assertEqual(client.delete(base+"/experiments/"+parent.name,headers={**owner,"X-Pulmo-Delete-Confirmation":"experiment:"+parent.name}).status_code,409)
            lock=c.acquire(self.root)
            try:self.assertEqual(client.delete(base+"/experiments/"+child.name,headers=child_header).status_code,429)
            finally:os.close(lock)
            self.assertTrue(client.delete(base+"/experiments/"+child.name,headers=child_header).json()["deleted"])
            self.assertTrue(parent.exists())
            self.assertTrue(client.delete(base,headers=case_header).json()["deleted"])
            self.assertEqual(client.get(base,headers=owner).status_code,404)
            self.assertEqual(client.get("/v1/cases",headers=owner).json(),{"cases":[]})
            self.assertFalse(self.case.exists())
        with patch.object(c,"config",return_value=None):
            self.assertEqual(client.delete(base,headers=case_header).status_code,503)

if __name__=="__main__":
    unittest.main()

