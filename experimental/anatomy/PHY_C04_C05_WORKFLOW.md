# PHY-C04 / PHY-C05 — research experiment workflow

The active browser case remains the source of truth. Export its complete research
case TAR from Case. Python execution is local; no server job or automatic
arterial/venous interpretation is introduced. Run commands from this directory
with the existing worker Python environment.

## PHY-C04: pulsatile vascular candidate

```sh
python case_vascular_preparation.py case.tar prepared-vascular --side left
python pulmo_automation.py prepared-vascular/execution-plan.json prepared-vascular/source vascular-work
```

The second command reports the branch stage execution key and waits for approval.
Review the candidate and record the exact key in a local approvals JSON before
rerunning with `--approvals-json approvals.json`. Use the resulting branch
package (see the stage receipt). Review graph node IDs, section validity and
selected branches. No arterial/venous identity is inferred. A candidate mask
with insufficient sections cannot support the haemodynamic experiment.

Create a JSON config with exactly `mode: "haemodynamics"`,
`geometry_manifest_sha256` (the actual branch-analysis.json SHA-256), and
`experiment` containing the explicit settings accepted by
pulmonary_haemodynamics_workflow.py: selected branch IDs, viscosity, density,
max section gap, sampled time grid, inlet node, exactly one pressure or flow
waveform, each remaining terminal's RCR parameters, optional quadratic branch
losses (empty object for none), and operator attestation.

```sh
python case_physiology_experiment.py prepared-vascular vascular-work/stages/branches/package vascular-result vascular-config.json
```

## PHY-C05: regional mechanics

```sh
python case_domain_preparation.py case.tar prepared-solid --selection lung --region-label 1 --mesh volume
python pulmo_automation.py prepared-solid/execution-plan.json prepared-solid/source solid-work
```

Use an explicit ROI if the native crop exceeds the element budget; optional
airspace coarsening is subject to the reported occupancy tolerances. A region
label is the actual label in the case, not a guaranteed named lung. Review mesh
quality, boundary face and node IDs. Approve the domain stage using its exact
execution key. Use mode "linear" or "hyperelastic", the domain.json SHA-256,
and experiment settings accepted by linear_solid_workflow.py or
hyperelastic_solid_workflow.py. Specify material, mesh digest, nodal
constraints, tractions and body force. Hyperelastic additionally requires load
steps. CT HU does not establish stiffness. Only a bounded single manifold
domain can be solved.

```sh
python case_physiology_experiment.py prepared-solid solid-work/stages/domain/package solid-result solid-config.json
```

## Return to the active case

Open Physiology, select both case-physiology.json and
case-physiology-view.json in the result directory. The browser checks the
active source, registry, candidate and view digest against the supplied
manifest. The full NPZ remains local. This is integrity checking, not an
independent certification of the supplied solver output. Waveform display
uses exact selected samples, while the FEM view shows actual boundary
connectivity, computed displacement (0 to 100% display) and owning-element
von Mises stress. The viewer does not change original anatomy. A new case
invalidates the prior result.

## Current boundary

Neither experiment implies measured perfusion or calibrated lung tissue
mechanics. Automatic browser-to-Python job dispatch, clinical validation,
fluid–structure coupling and full convergence assessment are not implemented
by these stages. The generated case objects remain research candidates.
