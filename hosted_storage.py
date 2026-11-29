"""OPS-01/02: explicit mounted-volume readiness and least-privilege startup."""
import os
from pathlib import Path
import stat
import sys
import tempfile

UID=10001
GID=10001
MOUNT=Path("/data/pulmosimu")
DIRECTORY="pulmo-cases-v1"

def mounted(path):
    # Linux mountinfo also detects same-device bind mounts.
    if path!=MOUNT or path.resolve()!=path:
        return False
    try:
        with open("/proc/self/mountinfo") as stream:
            return any(line.split(" - ",1)[0].split()[4]==str(path) for line in stream)
    except (OSError,IndexError):
        return False

def root_path():
    value=os.getenv("PULMO_CASE_MOUNT")
    if not value or Path(value)!=MOUNT or not mounted(MOUNT):
        return None
    root=MOUNT/DIRECTORY
    try:
        st=root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=UID or st.st_gid!=GID or st.st_mode&0o077:
            return None
        if not os.access(root,os.W_OK|os.X_OK): return None
        return root
    except OSError:
        return None

def readiness():
    if not os.getenv("PULMO_CASE_MOUNT"):
        return {"state":"NOT_CONFIGURED","ready":False}
    root=root_path()
    if root is None:
        return {"state":"MOUNT_OR_PERMISSIONS_INVALID","ready":False}
    try:
        with tempfile.TemporaryFile(dir=root) as f:
            f.write(b"pulmosimu-storage-probe")
            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            if f.read()!=b"pulmosimu-storage-probe": raise OSError()
        fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
        return {"state":"MOUNT_WRITABLE","ready":True}
    except OSError:
        return {"state":"WRITE_PROBE_FAILED","ready":False}

def initialize():
    # Only root entrypoint may initialize the exact dedicated mount; do not
    # recursively chmod/chown or change pre-existing data.
    if os.getenv("PULMO_CASE_MOUNT"):
        if Path(os.environ["PULMO_CASE_MOUNT"])!=MOUNT or not mounted(MOUNT):
            raise RuntimeError("Dedicated case volume not mounted")
        root=MOUNT/DIRECTORY
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            os.chown(root,UID,GID,follow_symlinks=False)
        st=root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=UID or st.st_gid!=GID or st.st_mode&0o077:
            raise RuntimeError("Private case directory permissions invalid")
    os.setgroups([])
    os.setgid(GID)
    os.setuid(UID)
    if os.geteuid()!=UID or os.getegid()!=GID:
        raise RuntimeError("Privilege drop failed")
    os.umask(0o077)
    port=int(os.getenv("PORT","8001"))
    if not 1<=port<=65535: raise ValueError("Invalid service port")
    os.execv(sys.executable,[sys.executable,"-m","uvicorn","server:app","--host","0.0.0.0","--port",str(port)])

if __name__=="__main__":
    if os.geteuid()!=0: raise RuntimeError("Bootstrap must start as root")
    initialize()
