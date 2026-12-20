"""AUT-C02/C03: private research intake receipts, not medical validation."""
import asyncio
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError
from uuid import UUID, uuid4

from fastapi import HTTPException, Request as HTTPRequest
from hosted_storage import root_path

MAX_BYTES = 256 * 1024 * 1024
TOTAL_BYTES = 4 * 1024**3
MAX_CASES = 100
RESERVE = 128 * 1024**2
UPLOAD_SECONDS = 120


def fail(status, code):
    raise HTTPException(status_code=status, detail={"code": code})


def config():
    if os.getenv("PULMO_RESEARCH_INGESTION") != "1":
        return None
    try:
        url = os.environ["PULMO_AUTH_URL"].rstrip("/")
        if not re.fullmatch(r"https://[a-z0-9]+\.supabase\.co", url):
            return None
        key = os.environ["PULMO_AUTH_PUBLIC_KEY"]
        if not key or "\n" in key or "\r" in key:
            return None
        allowed = {str(UUID(v.strip())) for v in os.environ["PULMO_RESEARCH_USER_IDS"].split(",")}
        root = root_path()
        if root is None:
            return None
        return (url, key, allowed, root)
    except (KeyError, ValueError, OSError):
        return None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def authenticate(header, cfg):
    if not header or len(header) > 8192 or not re.fullmatch(r"Bearer [A-Za-z0-9_.-]+", header):
        fail(401, "AUTH_REQUIRED")
    url, key, allowed, _ = cfg
    try:
        req = Request(url + "/auth/v1/user", headers={"apikey": key, "Authorization": header, "Accept": "application/json"})
        with build_opener(NoRedirect()).open(req, timeout=8) as response:
            user = json.loads(response.read(65537))
        uid = str(UUID(user["id"]))
    except HTTPError as e:
        if e.code in (401, 403):
            fail(401, "INVALID_SESSION")
        fail(503, "AUTH_UNAVAILABLE")
    except (OSError, ValueError, KeyError, TypeError):
        fail(503, "AUTH_UNAVAILABLE")
    if user.get("is_anonymous") is not False or uid not in allowed:
        fail(403, "RESEARCH_ACCESS_DENIED")
    return uid


def candidate(header):
    if header[344:348] == b"n+1\x00" or header[4:12] == b"n+2\x00\r\n\x1a\n":
        return "nifti_candidate"
    if header.startswith(b"\x1f\x8b"):
        return "gzip_nifti_candidate"
    if header.startswith(b"PK\x03\x04"):
        return "dicom_zip_candidate"
    fail(415, "UNSUPPORTED_IMAGE_CANDIDATE")


def syncdir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def acquire(root):
    fd = os.open(root / ".intake.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        fail(429, "INGESTION_BUSY")
    except BaseException:
        os.close(fd)
        raise
    return fd


def check_capacity(root, length):
    total = 0
    count = 0
    for owner in root.iterdir():
        if not owner.is_dir() or owner.is_symlink():
            continue
        for case in owner.iterdir():
            if not case.is_dir() or case.is_symlink():
                continue
            if not case.name.startswith("."):
                count += 1
            for asset in case.rglob("*"):
                if asset.is_file() and not asset.is_symlink():
                    total += asset.stat().st_size
            if count >= MAX_CASES or total + length > TOTAL_BYTES:
                fail(507, "STORAGE_QUOTA")
    if total + length > TOTAL_BYTES or shutil.disk_usage(root).free < length + RESERVE:
        fail(507, "STORAGE_QUOTA")


async def receive(request: HTTPRequest, uid, root):
    if request.headers.get("content-type", "").lower() != "application/octet-stream":
        fail(415, "OCTET_STREAM_REQUIRED")
    if request.headers.get("content-encoding", "identity").lower() != "identity":
        fail(415, "CONTENT_ENCODING_UNSUPPORTED")
    lengths = request.headers.getlist("content-length")
    if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
        fail(411, "LENGTH_REQUIRED")
    expected = int(lengths[0])
    if not 0 < expected <= MAX_BYTES:
        fail(413, "INPUT_BUDGET")
    if request.headers.get("x-pulmo-research-attestation") != "deidentified-research-only":
        fail(400, "RESEARCH_ATTESTATION_REQUIRED")
    lock = acquire(root)
    stage = None
    try:
        check_capacity(root, expected)
        owner = root / uid
        owner.mkdir(mode=0o700, exist_ok=True)
        syncdir(root)
        if owner.is_symlink():
            fail(503, "STORAGE_UNAVAILABLE")
        case_id = str(uuid4())
        stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=owner))
        digest = hashlib.sha256()
        size = 0
        header = bytearray()
        with (stage / "source.bin").open("xb") as out:
            async with asyncio.timeout(UPLOAD_SECONDS):
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > expected or size > MAX_BYTES:
                        fail(413, "INPUT_BUDGET")
                    if len(header) < 352:
                        header.extend(chunk[:352-len(header)])
                    digest.update(chunk)
                    out.write(chunk)
            if size != expected:
                fail(400, "LENGTH_MISMATCH")
            kind = candidate(header)
            quantity = request.headers.get("x-pulmo-ct-quantity")
            if kind in ("nifti_candidate","gzip_nifti_candidate") and quantity != "HU":
                fail(400, "CT_HU_DECLARATION_REQUIRED")
            out.flush()
            os.fsync(out.fileno())
        receipt = {"schema":"pulmo.case-receipt/1", "case_id":case_id,
                   "state":"RECEIVED_UNVALIDATED", "received_at":datetime.now(timezone.utc).isoformat(),
                   "source":{"kind":kind,"bytes":size,"sha256":digest.hexdigest()},
                   "ct_quantity_declaration":"HU" if quantity=="HU" else None,
                   "deidentification_certified":False,"clinical_navigation_allowed":False,
                   "processing_enabled":False}
        with (stage / "receipt.json").open("x") as out:
            json.dump(receipt, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        syncdir(stage)
        stage.rename(owner / case_id)
        stage = None
        syncdir(owner)
        return receipt
    except TimeoutError:
        fail(408, "UPLOAD_TIMEOUT")
    except OSError:
        fail(503, "STORAGE_UNAVAILABLE")
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        os.close(lock)


def read_receipt(root, uid, case_id):
    try:
        cid = str(UUID(case_id))
        if cid != case_id:
            raise ValueError()
        owner = root / uid
        folder = owner / cid
        path = folder / "receipt.json"
        if owner.is_symlink() or folder.is_symlink() or path.is_symlink() or not path.is_file():
            fail(404, "CASE_NOT_FOUND")
        receipt = json.loads(path.read_text())
        if receipt.get("case_id") != cid or receipt.get("schema") != "pulmo.case-receipt/1":
            fail(409, "CASE_RECEIPT_INTEGRITY_FAILURE")
        return receipt
    except (ValueError, FileNotFoundError):
        fail(404, "CASE_NOT_FOUND")
    except OSError:
        fail(503, "STORAGE_UNAVAILABLE")


def list_receipts(root, uid):
    owner = root / uid
    if not owner.exists() or owner.is_symlink():
        return []
    result = []
    for path in owner.iterdir():
        if path.name.startswith("."):
            continue
        try:
            cid = str(UUID(path.name))
        except ValueError:
            continue
        if cid == path.name and path.is_dir() and not path.is_symlink() and (path / "receipt.json").is_file():
            try:
                result.append(read_receipt(root, uid, cid))
            except HTTPException as e:
                if e.status_code != 404: raise
                # Another authenticated request may have removed it during listing.
    return sorted(result, key=lambda r: r["received_at"], reverse=True)


async def authorized(request):
    cfg = config()
    if cfg is None:
        fail(503, "PROCESSING_NOT_ENABLED")
    uid = await asyncio.to_thread(authenticate, request.headers.get("authorization"), cfg)
    return uid, cfg[3]


# Lifecycle mutations share the intake/worker lock. Hide atomically first so
# a partially removed tree can never be offered as a verified case or result.
TOMBSTONE = re.compile(r"\.deleted-(?:case|experiment)-[0-9a-f]{32}")

def remove_tree(path, kind):
    if path.is_symlink() or not path.is_dir() or path.resolve() != path.absolute():
        fail(409, "DELETE_INTEGRITY_FAILURE")
    tomb = path.parent / (".deleted-"+kind+"-"+uuid4().hex)
    try:
        path.rename(tomb)
    except OSError:
        fail(503, "DELETE_STORAGE_UNAVAILABLE")
    try:
        syncdir(tomb.parent)
        shutil.rmtree(tomb)
        syncdir(tomb.parent)
        return True
    except OSError:
        # The record is already withdrawn. The next worker pass retries
        # physical cleanup; never restore a partially purged tree.
        return False

def cleanup_deleted(folder):
    if not folder.is_dir() or folder.is_symlink(): return
    for target in folder.iterdir():
        if TOMBSTONE.fullmatch(target.name) and target.is_dir() and not target.is_symlink():
            try:
                shutil.rmtree(target)
                syncdir(folder)
            except OSError:
                pass

def delete_case(root,uid,case_id):
    """Delete the entire authorized case while holding the shared lock."""
    import hosted_workflow as workflow
    import hosted_experiments as experiments
    read_receipt(root,uid,case_id)
    case=root/uid/case_id
    if workflow.status(case)["state"] in ("NORMALIZING","ANATOMY_RUNNING"):
        fail(409,"CASE_PROCESSING")
    if any(experiments.job_status(p)["state"]=="RUNNING" for p in experiments.job_paths(case)):
        fail(409,"CASE_PROCESSING")
    complete=remove_tree(case,"case")
    return {"case_id":case_id,"deleted":True,"cleanup_pending":not complete}
