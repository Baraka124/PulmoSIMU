# OPS-04 CPU model provisioning
TotalSegmentator 2.13.0, CPU-only Torch 2.7.1, nnUNetv2 2.6.2.
The pinned upstream python_api.py uses Dataset117 for lung_vessels and
Dataset297 for robust lung crop. Build-only download through upstream provider
functions. Immutable weight inventory records per-file SHA-256, byte counts,
model/task IDs and installed primary dependency versions. These digests prove
local build integrity, not independent upstream authenticity. Review upstream
licenses and model terms and approve exact build manifest before real-data use.

Default Dockerfile build remains model-free (PULMO_BUILD_MODEL=0). Explicit
PULMO_BUILD_MODEL=1 installs the isolated venv, downloads weights and builds
manifest. Manual workflow "Optional CPU segmentation image" verifies the
image inventory with network disabled. This does not yet test real inference.
Model runtime checks immutable root-owned assets; per-case request binds
manifest digest. Python inference refuses implicit downloads and disables
telemetry and Python network sockets; host-level outbound isolation still
required. Model enablement still requires PULMO_RESEARCH_ANATOMY=1,
PULMO_MODEL_PYTHON=/opt/pulmo-model/venv/bin/python,
PULMO_MODEL_HOME=/opt/pulmo-model/weights and independently verified
PULMO_MODEL_OFFLINE_ATTESTED=1. Never set attestation merely because image builds.

Current Railway capacity 8 vCPU/8 GB, 5,000 MB case volume; no full-size
CT benchmark yet. Build model weights into image, not case volume. Case
intake still disabled until explicit approved user identity exists. Existing
scientific runtime remains usable independently of model provisioning.

## CPU dependency correction
Railway build logs showed torchvision dependency resolution replacing the
installed CPU torch wheel with a CUDA torch release. Both install phases
now explicitly constrain torch==2.7.1+cpu and torchvision==0.22.1+cpu.
Provisioning asserts both versions and imports torchvision. Requested model
builds must also pass weight integrity at runtime before healthcheck success.
