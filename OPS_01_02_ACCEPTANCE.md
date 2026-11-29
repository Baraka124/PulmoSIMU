# OPS-01/02 — deployment and storage acceptance
Existing Railway service PulmoSIMU in mindful-fulfillment, production,
GitHub Baraka124/PulmoSIMU main. At inspection the last successful deployment
was 11b077d (older PHY-C04/C05), not AUT-C10. No mount/domain/variables existed.
Keep a single replica and all PULMO_RESEARCH_* gates disabled for first
operational deployment. Dedicated volume path /data/pulmosimu; set
PULMO_CASE_MOUNT=/data/pulmosimu only when the actual volume is attached.
The startup bootstrap initializes only the dedicated private case directory,
then permanently drops to UID/GID 10001 before starting Uvicorn. Existing
directories must have correct owner and private mode; no recursive chown.
Startup verifies the actual Linux mount, a write/read/fsync probe and runtime
benchmark before ready. No configured mount returns NOT_CONFIGURED and the
API stays closed. Configured but invalid mount fails startup. CI builds the
image, checks HTTP closure with and without a real Docker volume, verifies
non-root service PID and restarts the mounted container.
No patient material used in the acceptance probes. Mount success does not
certify encryption, retention, backup or privacy governance. Public domain
and authentication activation remain separate gates; do not attach a domain
to the older runtime. Verify build logs and actual deployment SHA.
