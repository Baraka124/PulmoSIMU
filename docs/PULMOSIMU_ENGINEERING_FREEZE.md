# PulmoSIMU — DT.08.7 research-engineering freeze

**Release:** DT.08.7-EF1 · 31 December 2026

**Frozen code:** `faf57dc8010f8d1f4b67e1c8dd88ecca306454c1` · [source commit](https://github.com/Baraka124/PulmoSIMU/commit/faf57dc8010f8d1f4b67e1c8dd88ecca306454c1)

**Production:** Vercel `dpl_9iEnx42QX84g6KoFMQAKsKDtdjGi` READY, [PulmoSIMU](https://pulmosimu.vercel.app). Final acceptance: all 21/21 local regression scripts passed in 135.374 s on Node v24.24.0; 14 changed code files compared against exact GitHub contents before production promotion.

**Scope:** current computational platform and verified manufactured reference experiments. This is not a clinical-product freeze, a claim of diagnostic use, or a release of patient-calibrated simulation.

The three-cycle closeout follows the existing [phase ledger](PULMOSIMU_PHASE_LEDGER.md). Preserve this baseline in subsequent UI work; don't replace the native computational engines with display-only simulations.

## Engine boundaries and interfaces

| Area | Frozen interface / capability | Gate |
|---|---|---|
| CT and segmentation | Local native volume, exact spatial provenance; independent binary labels, brush/erase, contour, HU proposal, morphology, revisions, restore, export | Source, affine, label lock/revision, preview/apply, explicit computational limits |
| Graph and mesh | Native RAS geometry, topology, reviewed route and multi-waypoint/junction refinement, receipts | Candidate only; original masks/graphs remain unchanged until explicit authorized operations |
| A5.7 global geometry QA | `PulmoIntegratedQA.audit(input)`, `verify(receipt,input)`; exact global native lattice keys, single-cycle vertex links and balanced seam edges; static multi-label surface contact pairs; optional reconciliation to recorded native preview | Interactive maximum 64 active tiles and 120,000 retained triangles; per-pair and aggregate contact budgets; review findings, incomplete inventory and source mismatch remain explicit |
| Native motion | Exact-source paired field and native preview, fixed versus accepted sampled phases | No continuous collision certification from sampled pair counts; other verification receipts separate |
| B4.1/B4.2 reference physics | Manufactured reciprocal compartments, closed incremental vascular circuit and numerical convergence | Validated against separate numerical integrator of same manufactured equations, not measured physiology |
| B4.3 playback | `PulmoRegionalPlayback.build(regionalReceipt)`, `verify(receipt)`; exact source receipt, one 0–4 s clock (201 recorded samples), pressure/flow, storage, mechanical coordinates and counterfactual | Independently reconstruct resistive flows and volume storage; trapezoidal sampled continuity residual ≤0.001 mL. No interpolation or geometry-to-physiology binding. |

Global vertex-link and contact QA is a finite-precision surface candidate check, not anatomical accuracy, volumetric containment or clinical validity. Cross-label boundary contacts may be intentional. Sampled reconciliation compares category counts, not identities of contact events. All receipts explicitly withhold physiology admission.

## Running acceptance locally

Node 22+; no system-specific Python or external dependencies for these engine fixture tests.

```bash
node experimental/anatomy/dt08-freeze-acceptance.cjs
```

All 21 engine suites, including the dense offline fixture. Nonzero exit means at least one test failed. The suite does not establish clinical validity, actual paired CT registration or GPU/VR usability.

### Larger native labels, offline vertex links only

Export the existing A5.4 plan and packed mask locally for each active label. Run from repository root with a **new output filename**, using authorized local disk:

```bash
node experimental/anatomy/dt08-integrated-qa-cli.cjs global-qa.json plan.json mask.bin
node experimental/anatomy/dt08-integrated-qa-cli.cjs multi-label-qa.json planA.json maskA.bin planB.json maskB.bin
```

The runner checks each canonical plan against its mask, same exact CT identity and affine for all labels, streams all active tiles independently and retains global seam-link contributions under a 2,000,000-contribution budget per label. It reports incomplete coverage rather than passing if a budget is exceeded. It does **not** run global large-case contacts or moving checks; those remain withheld. Existing [native tile runner](PULMOSIMU_NATIVE_TILE_RUNNER.md) serves per-tile OBJ and receipt export. Do not upload sensitive CT-derived masks to unauthorized services. Report output is exclusive-create; no overwrite.

## Final evidence

| Check | Observed result |
|---|---|
| A5.6b / B4.2 (cycle 1) | Previously released at `ca1f32a5e53244bd5554d083d7a5c0333b2228ad`: multi-waypoint and three-arm junction review/replay; manufactured circulation reference. Both rerun in final suite. |
| A5.7 paired fixture (cycle 2) | 6,872 triangles, 10 active tiles, zero invalid vertex links, zero unbalanced seam edges; all three label-pair category counts identical at fixed phase; 356 point/edge cross-label contacts detected and retained as review findings. Phases 0, .25, .5, .75, 1 tested. Separate no-contact, identical-label overlap and stale-preview fixtures passed. |
| Native dense fixture | 512 × 512 × 256 (67,108,864 voxels), 6,389,760 foreground voxels, 2,016 active tiles, 1,711,616 triangles; 803,088 interior and 52,722 seam vertices, zero invalid vertex links, zero unbalanced edges. 316,362 seam link contributions; no global dense contact claim. Dense suite 38.669 s in acceptance run. |
| B4.3 numerical playback | All five admitted scenarios generated 201 synchronized frames over 4 s; coarse grid, nonpassive stiffness and invalid upstream rejected. Worst admitted pressure-flow residual 1.333e-15 mL/s, closed vascular increment 1.637e-14 mL, sampled storage quadrature 5.279e-5 mL against 0.001 mL gate. Canonical and tamper gates passed. |
| Live A5.7 (cycle 3) | Local manufactured CT: 40 × 40 × 28 at 1 × 1 × 2 mm. HU threshold + apply: 511 airway voxels (1.022 mL), 26 vein voxels (0.052 mL); 8 active tiles, 6,352 triangles, zero invalid vertex links. 2,188 cross-label candidate pairs (96 coplanar-area, 2,092 point/edge) explicitly retained; both self-pairs zero non-topological findings. Fixed tiled and monolithic counts agreed; five sampled phases reconciled with review findings. Both static and sampled canonical receipts verified, static receipt download completed. Undo invalidated report/export and rejected old receipt; redo restored 26 vein voxels. Motion preview accepted 9,532 spatial samples × five phases; no clinical admission. |
| Live B4.3 (cycle 3) | All four gates passed for airway scenario. Scrub to 4 s, reset, auto playback ended at sample 201/201; canonical paste replay and receipt download passed. Coarse grid refused playback and export. |
| Case bundle / rollback | Browser named multi-label bundle download completed, undo restored empty vein. Connection dropped during local file chooser re-import; live restore is **not verified** here. Offline regression suites cover multi-label bundle preview/restore/tamper/stale/lock and exact patch revision replay; user should repeat live import on a supported browser during UI acceptance. |
| WebGL / real CT | Browser indicated WebGL unavailable; native CPU projection and MPR were exercised, not GPU registration or XR. No real patient CT uploaded or tested. |

## Frozen vs. deferred

**Engineering freeze:** features and reviewed manufactured fixture behavior at the pinned code revision. No feature additions to engine modules during the UI redesign, except traceable regression/security fixes with acceptance rerun.

**Deferred/withheld:** approved deidentified real CT and paired acquisition, independent expert anatomical/segmentation/landmark reviews, real WebGL registered GLB and XR acceptance, historical R6.F43–45 / QA evidence reconciliation, independent external validation, all-nine-label patient anatomy, whole-volume global contact QA beyond explicit interactive budgets, continuous collision and real mechanics, patient-specific pressure/flow calibration (B5), longitudinal clinical digital twin. A native preview or closed manufactured volume is not evidence that ventilation or blood flow in a patient is established.

## UI-only continuation

The next workstream starts after this freeze, against its pinned baseline:

1. Inventory workflow and design shell: full-size imaging viewport, responsive docked workspace, restrained and original professional visual language inspired by medical imaging workstation patterns.
2. Segmentation tools: contextual tab/ribbon, threshold and region panels, mouse-based brush/polygon/contour, label tree, edit history and preview/apply/cancel.
3. Three-dimensional native anatomy and graph workspace: linked MPR/3D views, quantitative layers, graph/junction and contact review, status and visible source/receipt gates.
4. Simulation and review workspace: synchronized playback, separate manufactured reference lane, independent evidence/export actions.
5. Accessibility, input ergonomics, performance and visual consistency; rerun frozen computational acceptance and interaction tests before merging.

The UI must remain visually distinct from proprietary software; preserve functionality and provenance rather than copying an existing interface. No third-party trademarks, screen assets or exact lookalike. The shell can be iteratively developed without moving the engineering freeze marker.
