# PulmoSIMU · UI-F01 — workstation shell

Date: 2 January 2027  
Engine baseline: [DT.08.7-EF1](PULMOSIMU_ENGINEERING_FREEZE.md)  
Scope: presentation and interaction layout only. No scientific algorithm, source identity rule, solver, mask representation or computational acceptance gate changes.

## Interface

- Original local Anatomy Inspector becomes a three-region workstation: grouped workflow navigator, central 2 × 2 imaging viewport, contextual inspector.
- Source & reconstruction: Case, Anatomy, Segmentation. Analysis & simulation: Airways, Airflow, Physiology, Motion, Mechanics, Optics. Review & evidence: Evidence, Measurements. Every task retains its original button, destination and action.
- Separate view layout controls (MPR + 3D, CT, 3D), per-plane focus and shared source/display status. Existing CT/canvas nodes are not replaced.
- Independently collapsible navigator and inspector; display layers can be tucked away. Focus view temporarily hides the two docks and display-layer strip; Escape or Exit focus restores the prior state.
- Desktop inspector resize handle accepts mouse dragging or Left/Right arrows (Shift accelerates), Home/End; width is constrained by screen space. Only the preferred dock width is saved locally. No clinical or case data are persisted by this adapter.
- Responsive layout stacks the same workspace on narrow viewports. No clone or duplicate CT controls. Original dark charcoal/mineral-green palette and restrained typography; not an imitation of a proprietary application's screen.
- Source, visible provenance/gating and the existing clinical-withholding language remain. Computational engine and original workstation shell are unmodified; no automatic case loading or upload.

## Source and regression contract

Only the Anatomy Inspector HTML changed; two presentation-only files were added. All 263 original DOM identifiers and original script order are preserved. All 11 original task selectors and three source-plane canvases remain. New UI adapter only controls presentation classes, preference width, accessibility attributes and reflow signals. Frozen engine branch remains untouched.

## Next planned iteration

UI-F02 reorganizes segmentation-specific tools without adding new algorithms: mask inventory, label selection, brush/erase, contour, threshold/review and explicit apply/cancel; full-size MPR workflows and familiar editing ergonomics.

The underlying DT.08.7-EF1 research-only limitations, clinical data validation and WebGL/XR acceptance remain unchanged.

## Acceptance evidence — 2 January 2027

- Code commit `8634ec568d0b6962f814cd393c5eee715d9ee6f4`; production Vercel `dpl_9PCi5ywW9Srs6LRs6XGLb2VYpAGz`, READY, canonical alias `pulmosimu.vercel.app`.
- Complete freeze acceptance: 21/21 suites passed on Node v24.24.0, elapsed 141.656 s. Original engine scripts unchanged.
- Production desktop browser (1363 × 936 viewport): all three workflow groups and 11 task selectors accessible. Initial central viewport 869 px; width increased to 1363 px in focus mode; Escape restored the prior collapsed navigator/layers and open inspector. Selecting a task reopened the closed inspector. CT-only and single-coronal focus and return to balanced layout worked.
- Keyboard resize increased dock width from 320 to 344 px; real pointer drag subsequently increased it to 379 px. Source plane canvases remained in place and usable.
- Explicit synthetic NIfTI fixture (40 × 40 × 28; 1 × 1 × 2 mm), not a patient case: created airway label; additive HU threshold yielded 511 voxels / 1.022 mL. A real mouse paint click proposed 13 voxels; apply yielded 524 voxels / 1.048 mL; undo exactly restored 511 voxels / 1.022 mL.
- Existing draft reconstruction ran and reported 620 triangles with no boundary or non-manifold edges. This was the default **4× approximate occupancy-block** setting; reported surface volume ~4.70 mL vs exact mask 1.022 mL (+360.27%). It is a coarse visualization, not an acceptable quantitative surface or evidence of anatomical accuracy. No change was made to the existing extraction defaults or acceptance gates.
- WebGL unavailable in this browser: source GLB/registered overlay and XR were not independently exercised. The CPU native review and source CT workflows remain available. No actual patient CT, live bundle reimport or narrow-device acceptance was attempted here. Desktop UI-F01 acceptance does not certify these deferred requirements.

Status: UI-F01 completed and deployed; DT.08.7-EF1 research-engineering freeze remains intact. Continue with UI-F02.
