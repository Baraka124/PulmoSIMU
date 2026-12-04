# R3-04A — independent pulmonary venous network

## Scope
A synthetic, four-root venous forest in the fixed carina-origin RAS millimetre frame. The R3-02C central airway, R3-03A peripheral airway and R3-03C refined arterial graphs remain fixed inputs. This is not patient anatomy, venography, a left atrial reconstruction, clinical navigation or a perfusion model.

## Topological contract
A conventional (not universal) four-ostium arrangement:
- RSPV: right upper and middle lobar collection routes.
- RIPV: right lower lobar collection route.
- LSPV: left upper lobar collection route (including lingular territory).
- LIPV: left lower lobar collection route.

Each ostium is a separate authored boundary anchor, not a measured heart surface. Stored points run from proximal to distal for consistent geometry handling; the explicitly declared venous flow-direction convention is distal-to-ostium. No flow calculation is performed. No capillary connections or atrial wall are represented.

## Geometry
The venous graph is independently generated rather than copied from the arterial graph. A deterministic 20-mm grid is sampled in the five lobar domains; sites with <=16 mm difference in distance to the two nearest segmental airway endpoints are retained as interterritorial proxies. This is not actual intersegmental septal anatomy. The rooted lobar groups are recursively partitioned and routed toward collection sites. Candidate length, radius taper, lobar radial probes, a 1,800-branch budget and max depth 7 constrain generation. Failed routes are retained as unresolved site records.

Clearance uses exact line-segment distances on <=2 mm pieces minus the maximum piece radii of three modeled networks (airway, artery, vein); a 0.15 mm candidate threshold is enforced. Only local same-root venous parent/sibling junction exceptions are allowed. No cross-network junction exemptions. Proximal candidate paths are authored and bounded alternatives may be selected. A flagged proximal candidate would be retained for review but no descendants generated. Peripheral routes require whole sampled lobar containment, proximal lobar routes require endpoint containment. Numeric distances are conservative capsule proxies, not wall-to-wall physical measurements; null means no nearby candidate in the search index. Rendering uses approximate cylinders, not continuous vascular lumen geometry.

## Default result
- 4 ostial roots, 5 lobar routes, 660 peripheral branches = 669 venous branches.
- All nine proximal routes accepted; seven peripheral levels.
- 365 collection target sites, 335 within 20 mm of an assigned reached generated endpoint (91.8%); 30 unresolved due to clearance. Reached endpoints need not be graph leaves. This count is not physiological drainage coverage.
- Minimum finite conservative proxy margins (mm): airway 0.15497, artery 0.15048, prior vein 0.15029 (local junction exclusions).
- 20,155 independent peripheral centerline samples at maximum 0.5 mm spacing.
- Fixed input graphs: 1,755 airway branches and 1,644 arterial branches; combined synthetic inventory 4,068 branches, not a connected circulation.

| Lobe | Peripheral veins | Target sites | Near endpoint | Unresolved |
|---|---:|---:|---:|---:|
| RUL | 55 | 55 | 28 | 27 |
| RML | 28 | 15 | 15 | 0 |
| RLL | 220 | 111 | 111 | 0 |
| LUL | 154 | 80 | 78 | 2 |
| LLL | 203 | 104 | 103 | 1 |

## Inspector and verification
The independent venous worker runs after the audited refined arterial graph is available, without altering the arterial layer or its baseline comparison. Red venous candidates and amber flagged proximal candidates, lobe/depth controls, ostial table, site accounting and separate JSON export. Data-only functionality remains available when WebGL is unavailable. No XR procedural runtime changes.

Run `node tests/r3-venous-regression.cjs` and existing regression suites. Test coverage includes parent graph invariance, ostial mappings, direction convention, clearance recomputation, radii/parent continuity, independent centerline probes, site accounting, tamper rejection, deterministic reduced case, worker and no-WebGL UI protocols.

## Anatomical context
- [Normal pulmonary venous anatomy and non-anomalous variations demonstrated on CT angiography](https://pmc.ncbi.nlm.nih.gov/articles/PMC7715996/)
- [The Pulmonary Venous Return from Normal to Pathological](https://pmc.ncbi.nlm.nih.gov/articles/PMC8004191/)

## Open work
Remaining collection sites (especially RUL), realistic hilar variants, continuous vessel wall and left atrial geometry, artery-to-capillary-to-vein coupling, hemodynamics, and image/clinical validation. All clinical/procedure/perfusion readiness gates remain false.
