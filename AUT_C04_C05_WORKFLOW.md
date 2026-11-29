# AUT-C04/C05 — bounded hosted CT normalization and workflow state
Existing service, no additional deployments or databases. Research-only.
The existing AUT-C02/C03 upload gate remains disabled by default.
New NIfTI/gzip candidate uploads must send X-Pulmo-CT-Quantity: HU;
this is an operator declaration, not inferred calibration. Existing receipts
without it enter AWAITING_HU_DECLARATION (no mutation endpoint yet).
Set PULMO_RESEARCH_NORMALIZATION=1 only in an approved research environment
after the earlier storage and auth gates are configured and verified.
The server starts a polling loop; it serially claims cases via the existing
volume lock, holds it during normalization (uploads can receive 429), and
uses a subprocess with stripped environment, 120s wall clock, 90s CPU,
2 GiB virtual address space, 512 MiB file size and 256 MiB archive expansion
limits. This is resource limiting, not a security sandbox. Only one case runs
at a time; one GiB provisional scratch headroom is required within the 2 GiB
aggregate budget and on disk. Failed cases are terminal in this batch;
no automatic retry of invalid input, no user deletion or retention yet.
A process crash can leave partial work; subsequent scans clean and retry
NORMALIZING cases or recover a fully published package. Volume mount
permissions, host memory and live restart behavior must be verified.
Source hash is checked before and after processing, and the output receipt
binds to source hash and case ID. Published files are fsynced and renamed.
GET case/list returns a nested workflow object with state and normalized
shape, spacing, physical affine, intensity range, quantity evidence and hash
on success. Original receipt remains immutable. No raw asset HTTP download.
The existing imaging_intake.normalize performs decoding, DICOM conversion,
NIfTI orientation/calibration checks and finite intensity validation.
NORMALIZED_REVIEW_PENDING is not approval for segmentation, navigation or
clinical use. No solver dispatch, inference or browser integration yet.
The workflow state is a single-step durable normalization runner, not a
general DAG scheduler. Tests include actual small NIfTI fixture normalization,
integrity rejection, HU gate, storage gate and crash publication recovery.
