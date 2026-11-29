"""Linux x86_64 process-level network denial for trusted inference code.
Allows only AF_UNIX sockets for multiprocessing. Inherited file descriptors
must be closed by the caller. Not a general filesystem or hostile-code sandbox.
"""
import ctypes as C
import errno
import os
import platform
import socket
import subprocess
import sys

class Filter(C.Structure):
    _fields_=[("code",C.c_ushort),("jt",C.c_ubyte),("jf",C.c_ubyte),("k",C.c_uint32)]
class Program(C.Structure):
    _fields_=[("len",C.c_ushort),("filter",C.POINTER(Filter))]

def install():
    if sys.platform!="linux" or platform.machine()!="x86_64":
        raise RuntimeError("Unsupported inference isolation architecture")
    # seccomp_data: nr at 0, arch at 4, args[0] at 16. Reject x32 syscall ABI.
    deny=0x00050000 | errno.EPERM
    allow=0x7fff0000
    kill=0x80000000
    ins=[
        (0x20,0,0,4),(0x15,1,0,0xc000003e),(0x06,0,0,kill),
        (0x20,0,0,0),(0x45,0,1,0x40000000),(0x06,0,0,kill),
    ]
    # Block alternative I/O paths and process/FD injection.
    for nr in (425,426,427,321,101,310,311,438):
        ins += [(0x15,0,1,nr),(0x06,0,0,deny)]
    # socket and socketpair: permit only local Unix-domain transport.
    for nr in (41,53):
        ins += [(0x15,0,3,nr),(0x20,0,0,16),(0x15,1,0,1),(0x06,0,0,deny),
                (0x20,0,0,0)]
    ins += [(0x06,0,0,allow)]
    arr=(Filter*len(ins))(*(Filter(*v) for v in ins))
    prog=Program(len(ins),arr)
    libc=C.CDLL(None,use_errno=True)
    libc.prctl.argtypes=[C.c_int,C.c_ulong,C.c_ulong,C.c_ulong,C.c_ulong]
    if libc.prctl(38,1,0,0,0)!=0: raise OSError(C.get_errno(),"no_new_privs")
    # Install before any library creates threads; descendants inherit filter.
    if libc.prctl(22,2,C.addressof(prog),0,0)!=0: raise OSError(C.get_errno(),"seccomp")

def probe():
    # Test the kernel directly through libc, rather than Python audit hooks.
    libc=C.CDLL(None,use_errno=True)
    libc.socket.argtypes=[C.c_int,C.c_int,C.c_int]
    for family in (socket.AF_INET,socket.AF_INET6,socket.AF_NETLINK):
        fd=libc.socket(family,socket.SOCK_STREAM if family!=socket.AF_NETLINK else socket.SOCK_RAW,0)
        if fd>=0:
            os.close(fd)
            raise RuntimeError("Kernel network denial failed")
        if C.get_errno()!=errno.EPERM: raise RuntimeError("Unexpected socket failure")
    a,b=socket.socketpair()
    try:
        a.sendall(b"ok")
        if b.recv(2)!=b"ok": raise RuntimeError("Local IPC failed")
    finally:
        a.close();b.close()
    # A fresh exec must inherit the same restriction.
    subprocess.run([sys.executable,"-c","import socket,errno;\ntry: socket.socket(socket.AF_INET,socket.SOCK_STREAM)\nexcept OSError as e: assert e.errno==errno.EPERM\nelse: raise RuntimeError('network allowed')"],check=True,timeout=15,close_fds=True)
    print("PULMO_ISOLATION: KERNEL_NETWORK_DENIED",flush=True)

if __name__=="__main__":
    install()
    probe()
