# R6 QA.01 — Hosted workstation corrective acceptance cycle

Manual acceptance case 7f682fe8: the regional breathing job reached RESULT_REVIEW_PENDING and the animation/flow/volume traces moved. The video showed most of the canvas empty, a small scrolling inspector, point samples instead of continuous surfaces, and difficult result discovery. Separate failure c0821ca9 remains unclassified beyond the reported engine rejection. Scientific accuracy was not established.

## Changes
- Regional, coupled respiratory and cardiopulmonary result views occupy the main stage, including maximized mode.
- Exact completed experiment provides an Open result action without asset-name searching. A newly queued respiratory job opens its own verified result on refresh; failure is reported rather than silently leaving a queued message.
- Parent selector lists missing native source artifacts; an unambiguous single eligible parent is selected without attesting the operator's parameters.
- Respiratory results require source hashes, matching immutable publication and case authorization; ongoing access is revalidated. No source prerequisites removed.
- Regional sample viewer has wheel zoom, orbit and lobe selection, and synchronized pressure, volume and flow. Coupled native surface mode still requires all five native lobes and retains its explicit model boundary assumptions.

## Acceptance criteria / unresolved
1. Open existing regional result via Experiments > Open result; main stage should contain animation and traces. Play and scrub; rotate, zoom, isolate a lobe and restore view. Close and reopen; maximize/restore without losing the model.
2. Select coupled 3D workflow. If no parent, read exact missing artifacts; preserve the case. Investigate verified non-destructive native surface derivation separately (no automatic rerun or fabricated geometry).
3. Queue a *reviewed* new respiratory configuration; confirm auto-open only for the corresponding completed job, and confirm failure has visible status.
4. Continuous surface realism, segmentation QA, native atlas availability and coupled/cardio browser acceptance remain separate work. The regional result is samples with axial motion only, not a registered breathing scan or a deformed surface.
5. Tests verify parent gating and publication identity, but browser validation and numerical/clinical acceptance remain outstanding.

## QA.02–QA.05 corrective release
- New explicit MASK_DERIVED_DISPLAY coupled configuration derives five bounded smoothed GLB layers directly from verified native lobar labels. The original anatomy package remains immutable. Old native-surface configurations retain their original requirements. Output GLB and quality report are experiment-local, hash-linked and included in publication. Failed volume/topology or source checks reject rather than fabricate geometry. The coupled model still uses native voxel-center geometry for its numerical mechanics.
- Display labels, native/candidate provenance, opaque tissue-inspired material, categorical color option, orbit, zoom, lobe isolation, source-shape toggle and maximized workspace. Static atlas now prefers verified refined display when available, with explicit native toggle and transparent-lobe control.
- Cardiopulmonary result loads its exact verified coupled parent and synchronizes respiratory frame with perfusion; gas balances are clearly cycle mean. Both publication lineages and source identities are required.
- Assumed research example for each respiratory mode; explicit operator checkbox required. Next-workflow shortcut does not queue automatically.
- Automated checks: 14 dynamic/coupled Python tests, 7 cardiopulmonary Python tests, 2 actual hosted subprocess/publication tests, 11 JS tests, and a synthetic full browser workflow exercising WebGL, playback, isolation, zoom, maximize/restore, auto-open, linked perfusion and direct reopening. Browser API is a synthetic fixture; no real user session or patient data used.
- Local benchmark: manufactured 512×512×150 labels, 0.543×0.543×2 mm spacing; 376,656 displayed triangles, ~9 MB GLB, ~1.5 s extraction on development machine, absolute per-lobe volume differences below 0.3%. Not a performance guarantee for a CT-derived case.
- Reproduce browser smoke: install Playwright in the test environment, install its Chromium application, run `python tests/hosted/r6_workstation_fixture.py` from repository root, then `node tests/hosted/r6-workstation-browser.cjs`. Set PULMO_CHROMIUM to override the local executable or PULMO_FIXTURE to override the synthetic fixture path. Test uses browser request interception and no live service.
- User-side production acceptance remains necessary: same prior case, coupled workflow, Load assumed research example, explicitly review, queue, Play cycle; then next-workflow shortcut to cardiopulmonary. Display realism depends on source segmentation; no claim of clinically validated anatomy or motion.
