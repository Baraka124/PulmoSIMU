# R3-03C — bronchovascular geometry refinement

## Scope
Refine the R3-03B synthetic pulmonary arterial candidate against the unchanged R3-02C central and R3-03A peripheral airway inputs. The baseline remains reproducible via `generate(m,q,"R3-03B")` (default); the new candidate uses `generate(m,q,"R3-03C")`. Neither is patient derived or clinically validated.

## Changes
- The left upper lobar arterial trunk's authored distal seed moves from [-54,12,12] to [-54,22,-10] RAS mm. This allows both lingular associations (LB4/LB5) to be accepted, including the previously unresolved superior lingular LB4.
- After the original proximal bounded search, an independent waypoint/tip displacement search (4–20 mm steps, detour <=1.6 times incumbent length) resolves PA_LLL's negative conservative airway clearance margin. It remains an authored engineering candidate, not verified hilar morphology.
- For failed straight segmental/peripheral candidates, search one-bend polylines with 2–16 mm offsets, a bounded candidate budget of 650, a 1.65× direct-length cap and direction constraint. The accepted radii remain unchanged for every retained branch. 39 bent paths are accepted.
- All accepted paths use the existing 0.15 mm conservative capsule-margin threshold; proximal paths must now also meet it in the refined audit. No relaxation of lobar-domain probes or local junction heuristic. Independent 0.5-mm centerline tests sample all polyline pieces.
- Compare full candidates against identical airway source IDs, retain both JSON exports. Report recovered and lost IDs (comparison object) and net gain, not physiological perfusion.

## Default result, identical airway input
| Metric | R3-03B | R3-03C |
|---|---:|---:|
| Total arterial branches | 1038 | 1644 |
| Segmental associations | 17 | 18 |
| Peripheral associations | 1013 | 1618 |
| Associated modeled airway branches | 1030/1742 | 1636/1742 |
| Unresolved associations | 712 | 106 |
| Negative proximal flags | 1 | 0 |
| Minimum proximal airway margin, mm | -0.7913 | +0.1886 |

606 newly accepted associations, zero previously accepted associations lost (comparison checks IDs, not geometric equality). Seven peripheral levels. All 18 segmental associations are now represented.

| Lobe | Segmental | Peripheral | Unresolved |
|---|---:|---:|---:|
| RUL | 3 | 202 | 3 |
| RML | 2 | 87 | 0 |
| RLL | 5 | 647 | 0 |
| LUL | 4 | 285 | 0 |
| LLL | 4 | 397 | 103 |

Remaining unresolved reasons: 2 airway-clearance rejects, 1 arterial-clearance reject, 103 inherited missing-parent associations. A geometric association count is not a perfusion fraction. A zero count of negative flags is a result of the conservative capsule proxy and local junction exclusions, not clinical or continuous anatomical collision certification.

## Verification
`node tests/r3-arterial-refinement-regression.cjs`: 36 checks, including baseline/invariant preservation, independent 22,408 centerline samples at maximum 0.5 mm spacing, same radii on shared IDs, length and readiness tamper rejection, worker protocol, comparison and both export controls without WebGL. Existing 491 regression checks also pass. No physical headset, 3D compositor, CT or clinical validation.

## Inspector
The worker calculates and verifies refined and baseline candidates. The viewer displays the refined graph, lobe/depth filters, quantitative baseline comparison, and distinct baseline/refined graph export controls. The data-only fallback remains available without WebGL. XR procedural runtime is unchanged.

## Open work
Remaining distal unresolved subtrees, topology beyond simplified pulmonary lobar trunks, continuous vessel lumen wall mesh, pulmonary venous network, capillary connections, flow and validated procedural relationships remain unimplemented. All clinical, procedure and perfusion readiness gates remain false.
