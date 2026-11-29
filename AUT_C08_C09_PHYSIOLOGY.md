# AUT-C08/C09 — case experiments and derived asset publication

Hosted research-only; no new service. PULMO_RESEARCH_PHYSIOLOGY=1 is an
additional opt-in after earlier authenticated intake and normalization gates.
Case must have ANATOMY_REVIEW_PENDING and an integrity-verified anatomy package.
The owner explicitly attests review of the selected input for research and
supplies a complete experiment configuration; no inferred pressure, injection,
material, branch or boundary conditions. This is not clinical approval.

POST /v1/cases/{uuid}/experiments body:
{mode, parent_experiment_id, parent_sha256, parameters, review_attested: true}
Modes steady_airway (branch-analysis.json), transient_airway (completed steady
experiment flow-experiment.json with parent_experiment_id), fluid_fem
(domain.json, audited volume mesh; Stokes or Navier-Stokes). Parameters are
the exact contracts of anatomical_flow_workflow, transient_flow_workflow and
stokes_workflow respectively. All use SI physical units. The existing engines
enforce their own numerical bounds. Pulmonary artery/vein, tissue, FSI and
transient 3D FEM workflows remain offline until compatible anatomy and reviewed
inputs are integrated. No full lung CFD claim.

Persistent immutable request keyed by canonical request SHA-256; identical
submissions are idempotent, up to 12 experiments per case. Execution uses
the existing single storage lock and a bounded subprocess (300s wall clock,
240s CPU, 4 GiB virtual memory, 128 MiB file size), no inherited credentials.
256 MiB provisional aggregate result reservation; host quotas still needed.
QUEUED/RUNNING/WAITING_STORAGE survive restart, result publication recovered
after rename; failure terminal. Original case anatomy state preserved.
Result manifests, request, source and parent asset identities are checked;
each publication includes hashes and byte counts. No retry/delete yet.

GET /v1/cases/{uuid}/experiments lists job states.
GET /v1/cases/{uuid}/assets lists allowlisted anatomy and completed result
assets, with content-derived opaque IDs. GET .../assets/{id} verifies hashes
and returns private authenticated bytes with no-store. Original and normalized
CT, raw mask and cropped CT are not downloadable through this catalogue.
No public links, no unauthenticated access, no browser integration yet.
Derived files can still contain sensitive information; only approved research
data and infrastructure. Catalogue rehashes source and assets, so performance
needs full-volume testing. No range or clinical result approval workflow yet.

CI fixture tests execute a manufactured steady network through the actual
scientific engine and check duplicate request, publication and tamper rejection.
Real inference, hosted solver execution and full browser flow are unverified.
