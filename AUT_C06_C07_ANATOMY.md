# AUT-C06/C07 — hosted airway reconstruction and numerical-domain candidates

This batch integrates the existing TotalSegmentator 2.13.0 lung_vessels provider
contract (lung_airways label only) with case-linked anatomy, topology and
reference numerical-domain generation. The default CPU image does not install
the inference stack or weights. No alternative threshold mask or synthetic
anatomy is produced when the provider is absent. Arteries, veins, wall and lobes
are not published by this batch.

## Gate and deployment contract

Keep all earlier ingestion/normalization gates. Set PULMO_RESEARCH_ANATOMY=1,
PULMO_MODEL_PYTHON to the absolute interpreter of a separately provisioned
trusted model environment with TotalSegmentator==2.13.0, and PULMO_MODEL_HOME
to its pre-populated TOTALSEG_HOME_DIR. PULMO_MODEL_OFFLINE_ATTESTED=1 requires
operator verification of weights, licenses, egress restrictions and provider
resources. This attestation is not a sandbox or a proof of offline execution.
CPU only; allowlisted subprocess environment, process-group timeout (3600s);
the host must enforce memory, disk and network limits for model inference.
Geometry subprocess has separate 4 GiB address-space/240s CPU limits.

The authenticated owner POSTs /v1/cases/{uuid}/anatomy with no body and
X-Pulmo-Normalized-Sha256 matching the normalized asset after research review.
This is processing authorization, not clinical/anatomical approval. Case
ownership is checked before queueing. The existing volume lock serializes
execution; upload may get 429 while running. Cases resume on process restart
or recover published packages. Failures are terminal; no retry endpoint.
The default 2 GiB aggregate quota and 1.5 GiB scratch reservation can block
large studies. Host-level disk quota needed during inference.

The provider mask is immutable in the package, binary/frame validated and
bound to normalized CT. Existing topology and fidelity engines generate
mask.raw, topology/skeleton, airway GLB and reports. Branch and mesh engines
operate on an exact integer voxel crop with physical origin translated by
the original affine. No implicit interpolation, topology repair or downsampling.
Branch engine 8M grid, reference domain 2M grid and 50k foreground for volume
tetrahedra. Above budget: explicit blocked/surface-only states, not an
apparently completed full-scale CFD mesh. Geometry candidates remain
review pending; no boundary conditions, solver dispatch or clinical navigation.
Package inventory hashes are verified and published atomically.
GET case/list carries workflow state and summary; no asset download yet.

Tests use invented small analytic masks only to verify computational code;
they do not validate model inference or anatomy. Actual provider installation,
weights, inference, resource use, volume and hosted restart must be verified.
