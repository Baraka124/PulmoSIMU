# PulmoSIMU development continuity

Engineering baseline [f366395](https://github.com/Baraka124/PulmoSIMU/commit/f36639574b546e554bcf3dc6c0715e8796a3949f). Update this ledger at each handoff with the tested commit, evidence, unresolved issues and next action.

## Resume here

- [x] DT.08.5 production acceptance. In the authenticated atlas open the published refinement under Digital twin source anatomy → DT.08.4 → DT.08.5 → Audit native graph readiness. Record revision, integrity, components, cycles, seams, roots, terminal mappings and exclusion reasons in the restricted case record. Verify that unsupported source coupling stays disabled. Run the separate manufactured reference scenarios and record conservation and response. Correct rejection can pass the software check while anatomy remains ineligible.
- [ ] DT.08.6 integrated living 3D twin. Synchronize deformation, ventilation, circulation, gas exchange and inspection with one simulation clock. Keep reference experiments distinct from case anatomy. Require independently reviewed hydraulic geometry and boundary conditions before source-specific runs.
- [ ] DT.08.7 integrated verification. Check stability, conservation, regression, spatial alignment, browser performance and production behaviour. Track clinical validation separately.

## Proposed segmentation workstream

Start design alongside DT.08.6. Preserve DT numbering. Use existing CT inspection and case infrastructure. Keep the published source immutable.

- [ ] SEG.01 linked axial, coronal, sagittal and 3D views. Verify affine, laterality, physical spacing and HU calibration on a known phantom.
- [ ] SEG.02 mouse brush and eraser in millimetres, polygon, label locks, undo/redo and versioned drafts. Verify edits in orthogonal planes and after reload.
- [ ] SEG.03 live lower/upper HU preview within a selected region, connected seed growth, exclusion seeds and explicit apply/cancel. Test leaks and anisotropic voxels.
- [ ] SEG.04 contour interpolation, morphology, component selection and assisted segmentation proposals with review.
- [ ] SEG.05 airway and vascular branch review. Inspect centerlines, gaps, radii and artery/vein ambiguity against CT. Keep inferred repairs identified separately.
- [ ] SEG.06 compare revisions, rebuild derived surfaces and graphs, invalidate stale simulation results and repeat DT.08.5 checks. Verify export round trips and rollback.

## Historical continuity

Retain R6.F01–42, R6.QA.01–06, UI.14–19, AR.01–14, LL.01–25, C.01–05, PM.01–35, DT.01–07 including DT.05.1–4, DT.08.1–4 and refinement R1–R5. Reconcile R6.F43–45 and historical QA evidence before declaring closure. This inventory does not certify individual milestones.

Future research includes patient-specific calibration, longitudinal updates and independent validation.

## 2026-12-29 production checkpoint · 431c6a4

DT.08.5 software acceptance passed. Registry metadata and source receipt verified. Use Anatomy registry → Review digital twin evidence without 3D → 3D anatomy workspace → Audit native graph readiness. This workspace displays the report without requiring WebGL2. The browser lacked WebGL2, so rendering remains unverified. Improve automatic navigation to the report.

The independent recount found disconnected networks, cycles and unassigned terminal candidates. Source-specific coupling correctly remained withheld. No source edits or clinical validation. Both manufactured RLL 3× resistance experiments passed their numerical checks. Airway run Δ fresh gas −0.575 L/min. Microvascular run Δ venous outflow −1.051 L/min.

SEG.01–03 partial. Local inspector supports physical-radius brush, erase, HU-filtered paint, preview, apply/cancel, undo/redo on a bound binary mask. Export the local patch before leaving. Node fixture experimental/anatomy/draft-test.cjs passed with anisotropic spacing. Verify real browser strokes, draft reimport, 3D updates, region growing and polygon tools separately.

Next DT.08.6 synchronized reference playback and 3D integration. Preserve source exclusions.

## 2026-12-29 · DT.08.6-A and SEG.01–03 continuation

- DT.08.6-A implemented: accepted fine-step DT.08.5 solver frames drive an orbitable five-compartment schematic, a single non-looped timestamp, signed terminal airflow/arterial inflow/venous outflow, gas values, and baseline/perturbation comparison. Dedicated public reference workspace at experimental/dt08-living-reference.html and embedded in the case coupled-review result. No patient geometry, source coupling, native deformation or clinical prediction. Numerical acceptance, identity and synchronized frame closure required. DT.08.6 stays open for true generated/native 3D geometry integration, continuous motion, tissue mechanics, and source admission.
- SEG.01–03 extended: bounded physical-radius six-neighbour HU growth, explicit exclusion balls, polygon add/erase on one plane, atomic reversible patch transactions and exact source/mask-bound correction replay. Optional registered 3D change markers are displayed using existing CT-to-model registration; they do not regenerate a surface. Single binary structure per draft; explicit patch export/import. No source overwrite. SEG.01–03 still require real-volume browser acceptance, full label-lock workflow, volume/affine and 3D alignment verification.
- Regression evidence: experimental/anatomy/dt08-living-test.mjs passed independently for airway and vascular RLL 3×, 201 accepted frames each with exact same clock, rejection of foreign source and non-converged/corrupt results. experimental/anatomy/draft-test.cjs passed brush/eraser/undo/redo, bounded growth, exclusion, all polygon axes, patch round trip and mismatch rejection. These are engineering fixtures.
- DT.08.7, SEG.04–06, R6 reconciliation, later source-specific calibration and clinical validation remain open. Next: verify production and physically registered edited model, then add multi-label/contour interpolation and rebuild derived surfaces on a new revision.

Production acceptance: Vercel deployment f323a920 READY and canonical alias confirmed. Public DT.08.6-A airway RLL 3× accepted; scenario switch, signed arterial field, timeline scrubbing to 8.00 s, orbit and advancing playback observed in browser. Inspector and segmentation navigation loaded. Attempted synthetic CT file upload but browser transport disconnected; interactive voxel edit/registered 3D acceptance remains outstanding. Full repository CI evidence unavailable; two local engineering test scripts passed. No source-specific coupling admitted.

## 2026-12-29 · DT.08.6-B and SEG.04-A candidate

- DT.08.6-B: dimensionless generated lobar envelopes (five closed oriented meshes; schematic fissure bands, left medial indentation). Select anatomical envelope or the original compartments; solver frames drive anisotropic affine deformation with exact relative mesh volume ratio. No actual lung shape measured from CT, tissue mechanics, lobe contact/sliding, airway/vascular mesh coupling or clinical validation. Native graph admission remains unchanged.
- SEG.04-A: active-label registry for nine supported anatomical structures on the same verified CT, separate retained edits and locks, source-bound imports, creation of a blank manual binary label, signed-distance interpolation between two contours on parallel slices. Review the voxel proposal before apply; per-label undo/redo retained within session. Draft export as native RAS-mm NIfTI-1 binary mask (sform) or exact voxel-cell OBJ boundary, in addition to source-bound correction patch. Source CT, original mask, derived geometry and route/physiology gates are not overwritten. Labels are independent binary masks; cross-label overlap/containment QA is not implemented. No persistence across reload; export before leaving. Limits: 10,000 changed voxels per label, 64 contour slice interval, 250 MB registered base labels, 16 million voxels and 150,000 quads per surface export. Surface is unsmoothed, does not repair non-manifold contacts and is not promoted or registered in the current 3D view.
- Engineering fixtures: draft-test.cjs includes pointer contour workflow, proposal/undo, physical interpolation on three axes, label identity/lock, NIfTI header/payload, mirrored-affine OBJ winding and capacity rejection. dt08-reference-anatomy-test.mjs verifies manifold mesh edges and relative deformation volume at four ratios. Real-volume browser import/edit/export and registered surface acceptance remain open.
- Next: SEG.04-B scalable brush and contour editing / multi-label overlap and containment; SEG.05 local morphology, connected components, adaptive threshold and editable registered reconstructed preview; SEG.06 provenance/versioning, QA and reproducible pipeline. DT.08.6-C native anatomy visualization and independently gated respiratory motion; DT.08.7 source graph repair/admission and calibrated physiology research. Historical phases retained.

Production checkpoint a978459: Vercel dpl_Bs2XzcTBwFYKeQmRwgLVVTRVHQdy READY, canonical alias confirmed. Public airway RLL 3× reference accepted; generated lobar envelope rendered and playback advanced in browser. Inspector manual workspace opened, all nine label structures, lock, contour interpolation and export controls visible and disabled with no CT. Both airway and vascular fine reference tests passed. Real-volume edit, registration and export acceptance still outstanding. Visual lobar shapes are coarse, boundaries schematic, not anatomical fidelity. Instantaneous sample of LV outflow was labelled cardiac output in prior playback; clarify the instantaneous flow and display accepted cycle-mean cardiac output separately. No physiological calibration is implied.
