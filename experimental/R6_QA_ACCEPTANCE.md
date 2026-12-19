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
