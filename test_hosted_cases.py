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

if __name__=="__main__":
    unittest.main()
