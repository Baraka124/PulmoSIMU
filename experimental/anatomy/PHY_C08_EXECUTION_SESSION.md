# PHY-C08 — integrated physiological execution

The session is the local execution owner. It accepts the browser's complete
case TAR, retains verified intermediate assets, generates geometry through the
existing approval-gated DAG, and routes experiments through the existing
source-bound solvers. It is not a hosted job service.

## Initialize

From the anatomy worker directory using its existing Python environment:

```sh
python case_execution_session.py init case.tar my-session preparation.json
```

Preparation JSON has exactly protocol and preparation. Protocols:

| Protocol | Preparation settings | Experiments |
|---|---|---|
| airway | Native airway crop, mesh and section settings from case_domain_preparation | airflow; convergence if nested volume meshes requested |
| vascular | Explicit side, analysis-grid ROI and section settings | haemodynamics |
| solid | Lung candidate region/ROI, optional bounded coarsening, volumetric mesh settings | linear, hyperelastic |
| coupled | Native ROI, reviewed tissue digest and operator attestation; supply --tissue tissue.nii | fsi, sensitivity |

Example solid request: {"protocol":"solid","preparation":{"region_label":1}}.
The region label is the actual label in the case. No anatomical label or
material parameter is inferred. A preparation that cannot meet engine budgets
remains PREPARATION_REQUIRED.

## Geometry

```sh
python case_execution_session.py geometry my-session
```

The report gives each ready geometry stage's exact execution key. Review the
preparation and store approved keys as a mapping of stage ID to key. Run again
with --approvals-json approvals.json. Repeat for stages that were waiting for
dependencies. Keep prior approvals in the mapping. Coupled preparation
already generates the two meshes and interface for explicit review.

## Experiments

An experiment request has exactly mode and parameters. Parameters follow the
existing solver contracts in PHY_C04_C05_WORKFLOW.md and
PHY_C06_C07_WORKFLOW.md. Airflow follows anatomical_flow_workflow.py.
The session supplies geometry manifest digests and, for solid experiments,
the chosen mesh asset's digest. For coupled experiments it supplies exact
prepared mesh digests and interface face pairs. Conflicting explicit values
are rejected. Boundary node/face IDs, fluid properties, material properties,
loads, waveform, constraints and relevant attestations remain explicit.

```sh
python case_execution_session.py experiment my-session experiment-one experiment.json
```

The first call returns WAITING_APPROVAL and an execution key. Review the
generated geometry and exact experiment inputs, then repeat with
--approval followed by that key. Identical approved executions are reused
only if their asset inventories match. Changing parameters requires a new
experiment ID and approval. Engine revision changes require a new session.
A failed solver does not produce a completed result package.

## Workstation

The session publishes session-report.json after preparation, geometry and
completed experiments. Open Physiology, choose Open local session directory,
select the session root and choose a completed experiment. The browser
checks source/registry identities and the result receipt and view file hashes.
For modes with physiology view files, Inspect selected result loads them
without selecting individual files. Other experiments retain their numerical
packages on disk. Source and digest matching is not independent certification.

This implementation provides local integrated orchestration, not automatic
browser-to-Python dispatch, remote authentication, cloud storage, clinical
validation, or a fully coupled whole-lung multiphysics solver.
