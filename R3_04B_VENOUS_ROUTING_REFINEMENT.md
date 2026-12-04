# R3-04B — monotonic pulmonary venous routing refinement

## Acceptance contract
The R3-04A.0 graph remains reproducible and separately exportable. No baseline venous branch or accepted site record is modified. The R3-02C central airway, R3-03A peripheral airway, R3-03C artery, four ostial anchors, 365 target locations, 20-mm endpoint proximity threshold, 0.15-mm capsule clearance threshold, seven-level limit, 0.35-mm radius floor, binary peripheral branching and 1,800-branch budget are retained.

## Method
For each unresolved site, in stable baseline order:
1. Search previously available accepted same-lobe peripheral endpoints within the unchanged 20-mm geometric proximity threshold.
2. Otherwise attempt an additive branch from an eligible existing peripheral parent with a spare child slot, depth and radius capacity. Rank nearby parents and candidate direct or two-segment detour paths; accept only sampled lobar containment and conservative capsule clearance against the fixed airways, arteries and all previously inserted veins.
3. Retain explicit unresolved records if bounded search fails. Ledger records the original endpoint, distance and reason and the new endpoint, distance, status and reason. Existing endpoints may be baseline branches or previously accepted recovery routes. No assertion of drainage equivalence or new physical connections is made.

The refinement verifier independently recomputes the baseline and refined audit, enforces preserved baseline branches and reached site records, target/setting identity, chronological recovery provenance, branch limits, and ledger reconciliation. All readiness flags remain false.

## Default result
| Lobe | Baseline near | Refined near | Targets | New routes |
|---|---:|---:|---:|---:|
| RUL | 28 | 55 | 55 | 8 |
| RML | 15 | 15 | 15 | 0 |
| RLL | 111 | 111 | 111 | 0 |
| LUL | 78 | 80 | 80 | 0 |
| LLL | 103 | 104 | 104 | 0 |
| Total | 335 | 365 | 365 | 8 |

- 669 original venous branches preserved; 677 final (4 ostial, 5 lobar, 668 peripheral).
- 30 recovered proxies: 8 directly routed, 10 reassigned to original endpoints and 12 reassigned to previously accepted recovery endpoints.
- 30 candidate routes evaluated, eight accepted. Four new paths use a two-segment detour. New route lengths 22.15–54.87 mm; distal radius 0.35 mm. This is an engineering radius floor, not measured vessel morphometry.
- New route minimum finite capsule margin proxies (mm): airway 0.24469, artery 0.16809, prior vein 0.39716. Whole-network minima remain 0.15497, 0.15048, 0.15029 respectively (local venous junction exceptions).
- Combined branch inventory 4,076 (1,755 airway, 1,644 artery, 677 vein), not a coupled circulation.

365/365 means geometric proximity to assigned accepted endpoints, not complete venous drainage, capillary coupling, clinical anatomy, vessel wall validation or perfusion. These are synthetic targets on the fixed proxy grid, not 365 independent physical drains. No atrial mesh, haemodynamic calculation, clinically validated lumen, continuous domain/clearance certification or procedural integration.

## Inspector
Independent worker delivers the baseline, refined graph and comparative audit. Inspector reports per-lobe comparison, provenance split, four anchors, baseline/refined JSON exports and existing visualization controls. Numerical reports and exports are available without WebGL. No change to XR runtime or prior artery graph.

## Regression
Run `node tests/r3-venous-regression.cjs`. Regression includes unchanged original graph/target/thresholds, deterministic recovery, independent half-mm centerline probes, clearance recomputation and tamper rejection, worker protocol, and no-WebGL UI and baseline export.
