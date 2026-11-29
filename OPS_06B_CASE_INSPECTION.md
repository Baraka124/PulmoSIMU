# OPS-06B — First real case, inspection and inference gate
The existing case 5e228203 reached NORMALIZED_REVIEW_PENDING; production logs
show authenticated GET /v1/cases and POST /v1/cases 201, with browser CORS
preflight 200. The case must remain in its existing persistent volume.
This revision adds a SHA-256-bound owner-only native voxel CT overview, fixed
lung window, and kernel seccomp network-denial probe for the CPU model.
The seccomp filter blocks non-Unix sockets, io_uring and selected FD injection
syscalls; it is inherited by worker descendants. It is not full hostile-code
containment. Trusted installed model code is still required. Startup probes
verify libc socket denial, Unix IPC, inheritance and provider imports, with no
patient input. Anatomy requires verified model inventory, successful isolation
probe and explicit offline attestation; do not attest or activate until logs
pass. No full-sized reference inference, latency or memory benchmark yet.
Preview uses native voxel planes, not guaranteed anatomical orientation;
fixed pixel aspect display is a source overview, not measurement software.
No CT is stored in Git. Keep physiology disabled.
