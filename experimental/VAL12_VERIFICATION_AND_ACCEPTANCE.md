# PulmoSIMU — consolidated research acceptance record

## Scope
This record closes the initial twelve-phase implementation roadmap at the source-code level. It does not certify the system for clinical use, patient-specific navigation, real-time coupled mechanics, or hardware deployment. No experimental patient data are introduced by the regression fixtures.

## Canonical paths
- Main branch is the integration baseline.
- Root launcher: quest-short/index.html via vercel.json.
- Original procedure and immersive adapter: index.html and experimental/xr/procedural-immersive.js.
- Source-study library: experimental/study-library.html.
- Offline computational execution: experimental/anatomy/pulmo_automation.py.
- Local scientific scalar export: experimental/anatomy/immersive_field_export.py.

## Verification versus validation
| Area | Existing software evidence | Required independent evidence |
|---|---|---|
| Imaging and segmentation | Source hashes, alignment, deterministic ROI candidates | Expert masks, modality-specific datasets, observer variability, topology and boundary coverage |
| Anatomy and meshes | Physical coordinates, topology audits, mesh quality, refinement | Independent dimensional and topology comparisons; surface-fitted mesh convergence |
| Reduced-order flow | Mass/energy balance, analytical RC solutions | Measured pressure/flow, parameter uncertainty, independent waveforms |
| Three-dimensional fluid | MINI mixed FEM, transient and nonlinear regression tests | Manufactured solution convergence, independent solver and flow phantom comparison |
| Tissue mechanics | Analytical strain and stress, force/moment balance, finite deformation guards | Material testing and independent displacement/strain measurements |
| Haemodynamics | Explicit terminal impedance, pulsatile conservation | Measured vascular waveforms and distal boundary calibration |
| Fluid–structure coupling | Interface transfer and small-deformation equilibrium | Moving-wall benchmark, dynamic coupling and wall reconstruction evidence |
| Inverse modelling | Parameter recovery, local rank and held-out samples | Identifiability across experiments, uncertainty and external data |
| Instrument mechanics | Static discrete bending and sampled contact | Calibrated force/displacement, friction and torsion experiments |
| Physical–digital integration | Explicit calibration, timestamps and comparison | Physical sensor acquisition, calibration certificates and clock checks |
| Automation | Local dependency execution and hash-bound stage reuse | Cloud integration, resource budgets, concurrency and real case acceptance |
| Immersive inspection | Source identity checks and display-transform restoration | Quest controller and hand interaction, field alignment and MR placement on-device |

## Known limitations
- Offline Python packages are not automatically executed by browser upload or deployed cloud jobs.
- Current meshes are bounded research domains; workstation-scale full thorax simulation has not been demonstrated.
- Current FSI is quasi-static; instrument friction is postprocessed.
- The scalar overlay is a local nodal point display, not volumetric rendering or live solver coupling.
- Source matching is not proof of independent anatomical accuracy.
- No clinical navigation, treatment selection or physiological calibration claims.
- Hardware and hosting acceptance must be tied to exact commit, device, browser and case identifiers.

## Release checks
Use the repository Actions runs at the exact candidate commit, not the status of a prior commit. The worker suite passed at 3c24dde (run 46190996936); the updated release suite and model-tests job passed at 9ec831f (runs 46191533857 and 46191533834). Browser smoke at that commit still failed on an old launcher capability assertion; the follow-up fixes require new run evidence. Cross-model tests added at 65aa710 include small-strain constitutive limit, first-order RC temporal convergence, and Stokes pressure reversal. Do not mark them passed until the worker run completes.

## Acceptance checklist
1. All relevant software workflows pass on the selected release tree.
2. Verify source-study identity and actual multi-structure dissection/restore on Quest, including CT section alignment and field overlay attachment.
3. Record physical instrument calibration and independent experiments.
4. Execute a real authorized case end to end with explicit scientific boundary/material assumptions and compare against independent evidence.
5. Confirm the production deployment references the same accepted revision; verify cloud data permissions and job isolation.
6. Retain failed evidence and unresolved issues; never equate a regression pass with clinical validation.
