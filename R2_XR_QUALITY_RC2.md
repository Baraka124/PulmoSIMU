# R2-HMI10-CDE-RC2 — XR quality acceptance pass

RC2 continues RC1 without adding new modules or changing source anatomy, physics, or bronchoscopy motion. The existing operating suite and protected procedure display lanes are retained.

## Corrections
- A procedure experiment requires a successful offscreen source render within the existing 250 ms freshness limit, not just a live status. If it becomes stale/unavailable, the trial terminates and commands are neutralized. This is source render freshness, not compositor presentation telemetry.
- On XR session end, active alignment, selection and procedure trials terminate before desktop source visibility/transform restoration.
- Panel edit acquisition requires a free anatomy workspace. Both hands and controllers cannot simultaneously own the edit. The existing conservative angular anatomy-overlap guard now also applies to controller console movement; procedure lanes remain fixed.
- The local session report adds xrQualityEvidence: cumulative counts per visible panel, geometric glyph-angle minimum, below-target observations and truncated-label observations. Samples are geometry observations at the existing 500 ms interval; no raw poses or images are included. Physical readability and occlusion verification remain false.

## Software checks
- tests/hmi10-regression.cjs: 64 checks of protocol math/state, quality aggregation and static integration.
- tests/xr-quality-regression.cjs: 20 checks, including all 12 combinations of procedure layout, focus, reading mode; video freshness and reset; session CPU/callback observations.
- These checks were executed against fetched source, not a local browser/headset build. All 84 passed; geometric layout checks are at the authored operator anchor only. Neither display comfort nor frame rate on Quest is established. Local git access failed DNS resolution; full browser regression and production deployment remain unverified.

Re-run at the repository root:
    node --check experimental/xr/procedural-immersive.js
    node tests/hmi10-regression.cjs
    node tests/xr-quality-regression.cjs

## Physical acceptance required before final freeze
1. Confirm RC2 is actually served. Open reference anatomy, then test direct pinch, release, interruption, two-hand manipulation and hand/controller transition. No unexpected motion.
2. Inspect standard, near and seated reach presets, minimize/restore, reposition console, and read labels from normal posture. Check for overlap, glare, depth conflicts and unintended selection.
3. Run selection and alignment tasks; exit XR during alignment and verify desktop anatomy returns exactly to its prior visible state.
4. In the existing reference bronchoscopy station verify video clarity, branch transitions, both input modalities and safe stop during source/video or tracking interruption. Export the session report and inspect the quality evidence, CPU timing, input interruption counts, and trial termination reasons.
5. Exercise the desktop CT/import/reconstruction workflows independently; this RC does not change the clinical/source processing pipeline.

No claim of clinical validation, actual force, calibrated accuracy, GPU timing or production deployment is made.
