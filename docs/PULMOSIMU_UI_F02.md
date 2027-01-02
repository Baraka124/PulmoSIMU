# PulmoSIMU · UI-F02 — source-linked segmentation workspace

Date: 2 January 2027  
Engine baseline: [DT.08.7-EF1](PULMOSIMU_ENGINEERING_FREEZE.md)  
Previous presentation baseline: [UI-F01](PULMOSIMU_UI_F01.md)

## Interface contract

- Five contextual sections: **Masks**, **Edit**, **Refine**, **3D**, **Review**. Grouped mask inventory lists only loaded labels under whole-lung, lobar, airway and vascular headings with active and locked states. Familiar display names map to the original structure IDs; the immutable base masks and per-label history remain independent.
- The active label, exact original voxel/volume/Dice status, lock and source status, proposal hint, apply/cancel and undo/redo stay together. The original source manifest and binary-mask import inputs remain outside the engine-managed draft controls so imports remain available before a label exists.
- Viewport shortcuts for Navigate/Paint/Erase/HU brush/Contour and Apply/Cancel/Undo/Redo plus conditional Close contour and Stop calculation. The active mode, lock and proposal count remain visible in focus mode; every shortcut delegates to its original control and observes its disabled state.
- All eight original modes remain available in Edit. The original physical radius and HU bound inputs are shared by Edit and Refine; ROI threshold (add/replace), Otsu, morphology, component selection, cavity and gap repair are available without algorithm changes. An explicit warning separates legacy immediate crosshair edits/discard actions, which reset history, from reviewed proposals.
- Surface sampling, native mesh QA, centerline and living native tools remain in 3D. Patch, binary-mask, voxel-boundary, saved-revision, case-bundle and fingerprint controls remain accessible in Review; original limitations are retained.
- Tabs support Arrow keys/Home/End and roving focus. Existing original nodes and event handlers are retained, with a preflight check of the complete direct-child contract. A mismatch leaves the original controls intact. The UI adapter neither reads nor stores CT bytes, mask arrays, geometry, receipts or solver state; no extra scientific or clinical acceptance is introduced.

## Engineering verification

Only the original Anatomy Inspector HTML changed; two presentation-only files added. No engine modules or acceptance runner modified. Adapter syntax checked. Static original dynamic control template: all 48 original top-level nodes accounted for (46 ID-bound controls/groups + 2 original section headers). Production browser: 509 unique runtime IDs, no duplicates. All existing script order and static IDs retained.

Complete freeze regression run: **21/21** suites passed on Node v24.24.0, elapsed **140.683 s**. Frozen engine branch untouched.

## Browser verification

Staged deployment `dpl_A3wube6RJmgYWGb4rjgGA2ghZ5w1` (code `b4d20455b60a8056282046ac5e1ba11541ebf11f`):
- Explicit opt-in synthetic CT fixture (40×40×28, 1×1×2 mm); no patient image. Matching-mask import controls remained enabled before creation; created an empty airway label and selected Refine.
- Fixed additive HU -1024…-800, crosshair ROI half-width 25 mm: preview 511 voxels, base remained empty until Apply. Applied 511 voxels / 1.022 mL.
- Mouse paint radius 2 mm added 13 voxels; focus mode hid docks while preserving controls; Apply yielded 524 voxels / 1.048 mL; Undo restored 511 voxels / 1.022 mL.
- Created independent pulmonary vein label, locked it, verified Paint and Erase unavailable, reselected retained airway draft with unchanged 511 voxels. Grouped inventory showed correct active and locked labels.
- Four mouse-selected contour vertices yielded 56 proposed voxels. Cancel preserved 511 voxels. A radius-2-mm dilation generated 1,046 proposed changes; cancelled without applying. Neither proposal changed the mask.
- Native lattice reconstruction at stride 1: 5,968 triangles; mask 1.022 mL, surface ~0.99 mL (reported -2.97% vs mask); 0 boundary edges, 0 non-manifold edges/vertices, no orientation conflicts. This local numerical QA does not establish anatomy accuracy, global self-intersection or spatial-overlap fidelity, source GLB registration or clinical validation.
- Review tab exposed existing correction/export/revision controls; ArrowRight from Review selected and focused Masks, with only one active tab panel. No file reimport/export or clinical admission was attempted.
- Visual desktop inspection: three-region workstation, clear mask groups and persistent toolbar. Clarified the empty 3D surface placeholder, stopped long CT filenames wrapping, and showed the exact pending voxel count and lock state in the final viewport toolbar.

Production code `8c24f714c5db4d9f1ed3d63eaa7e8ffd46540871`, Vercel `dpl_6vh7UCcbJUL4bwjiZzK3nZc9iZUL` READY and canonical alias confirmed. Repeated actual fixture loading, 511-voxel threshold preview and apply, 13-voxel mouse paint, focus mode proposal count, apply to 524 and undo to 511. Rebuilt native 5,968-triangle preview with identical QA. Final synthetic workstation left in the Masks tab with native CPU 3D preview visible.

## Limitations and next phase

UI-F02 reorganizes existing functions; it does not invent a new segmentation algorithm, train an AI model, or authorize a medical decision. Native preview was explicitly chosen instead of changing the existing 4× default. The former approximate coarse surface discrepancy is not fixed by a UI change. WebGL unavailable in the test browser; real CT, narrower-device layout, actual case reimport and clinical validation remain deferred. No protected patient data were used.

**Complete:** UI-F01, UI-F02 (2/5 UI phases). **Next:** UI-F03, 3D reconstruction and anatomical modelling workspace: contextual multi-object organization, reconstruction quality and visual inspection, object visibility and evidence, without modifying frozen extraction or registration rules.
