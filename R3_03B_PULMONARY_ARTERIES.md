# R3-03B — synthetic bronchovascular engineering reference

## Scope
A separate pulmonary arterial graph in the R3 inspector, associated with the unchanged R3-02C central and R3-03A peripheral airway geometry. No pulmonary veins, capillary bed, RV outflow reconstruction, vascular wall, blood flow, pressure, perfusion, CT validation or clinical navigation. This does not activate XR/EBUS procedures.

## Model
The graph starts with an authored main pulmonary artery, right and left pulmonary arteries, and five simplified lobar trunks. The topology is a deliberately simplified candidate, not a normative arrangement. Proximal geometry is independently authored and can be adjusted within a bounded directional search. Segmental and peripheral candidates are associated with airway IDs, not assumed to be anatomically correct. Directions and endpoint gaps are deterministic engineering parameters. Routes with inadequate clearance or domain probes are rejected; children of unresolved routes remain unresolved. RAS millimetres, carina origin, same synthetic lung envelope.

The clearance proxy uses exact line-segment distances for subdivided centerlines (pieces no longer than 2 mm), subtracting each piece's maximum radius. A spatial index identifies nearby candidate pairs; null means no candidate in the searched neighborhood, not infinity or measured distance. Generated paths require a 0.15 mm conservative proxy margin against airway and prior arterial pieces, except local arterial junction exclusions for direct parents/siblings. Domain probes (26 directions at sampled centerline positions) are not continuous wall containment. Proximal candidates are retained even when flagged; the graph is neither a continuous lumen mesh nor an anatomically certified model. Arterial margins refer to the earlier inserted branches; subsequent generated branches are checked against previous branches. The displayed tubes approximate taper and are not the collision geometry.

## Default candidate
- 1,038 arterial branches: 8 proximal + 17 segmental + 1,013 peripheral.
- 1,030 of 1,742 airway segmental/peripheral associations generated (59.1%); 712 unresolved, including one segmental association.
- 7 additional levels; all five lobe domains represented.
- One negative proximal conservative clearance margin: PA_LLL vs LUL, approximately -0.79 mm. No negative proximal arterial-to-arterial proxy margin outside the local junction heuristic. The amber flag is not a verified physical overlap.
- Unresolved reasons: 29 airway-clearance rejections, 3 arterial-clearance rejections, 680 inherited unresolved parents.

| Lobe | Segmental | Peripheral | Unresolved |
|---|---:|---:|---:|
| RUL | 3 | 157 | 48 |
| RML | 2 | 75 | 12 |
| RLL | 5 | 409 | 238 |
| LUL | 3 | 175 | 111 |
| LLL | 4 | 197 | 303 |

## Inspector
Blue arterial layer with amber clearance flags; independent lobe and depth filters; JSON export of all graph records, margins, flags and unresolved associations. Arterial generation/verification runs on a worker after the peripheral graph is generated, so the inspector rendering thread is not blocked during arterial routing. When WebGL is unavailable, graph statistics and JSON exports still work with visual-only controls disabled. If the worker fails, the layer is withheld and a status appears. The existing airway model and XR runtime are unchanged.

## Verification
Run `node tests/r3-arterial-regression.cjs` plus the existing regression suites. Tests check deterministic output, association accounting, parent continuity, independent 0.5-mm peripheral centerline domain sampling, distance math, audit tampering, readiness gates, worker success/failure, no-WebGL report/export fallback and reduced-case repeatability. No physical headset or clinical imaging validation.

## Anatomical background (not fitted morphometry)
- [Pulmonary vascular anatomy & anatomical variants](https://pmc.ncbi.nlm.nih.gov/articles/PMC6039811/)
- [Pulmonary arterial hypertension: imaging review](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500786/)

## Open work
Resolve the remaining proximal clearance flag and segmental association, improve branch routing and replace simplified hilar topology with clinically reviewed variability. Only after independent morphometric, spatial and imaging validation should the model be considered for vascular proximity or an EBUS training case.
