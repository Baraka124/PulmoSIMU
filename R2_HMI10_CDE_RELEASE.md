# R2 HMI10-C/D/E — Integrated interaction research RC1

## Scope and limits
C adds a reference bronchoscopy experiment using the existing certified source-motion engine, not patient-specific anatomy, a new motion solver, real instrument force or a clinical competency test. D adds descriptive local reporting stratified by input/configuration, plus an optional single-item perceived-effort rating (0–10, not a validated fatigue/workload scale). E consolidates input guards and dependency-free regression fixtures. No new rooms, alteration of the reference/CT mesh, cloud storage or automatic raw trajectory export.

## C: experiment protocol
1. Enter the existing interventional reference procedure (VR only). Select navigation mode, empty working channel, EBUS off, unarmed physical controls, live endoscopy. Select controller or hand procedure, hand gain and steering before trial. Both relevant input sources must be tracked. Hand procedure uses two tracked hands and no gamepads.
2. Withdraw to tracheal entry (segment 0, parameter 0–0.03), center tip (normalized H/V magnitude ≤0.05), release grips and stop insertion. The exact starting arc length, diameter, insertion profile, gain and steering configuration are recorded. The starting offset is not guaranteed identical across repetitions.
3. Science / Layout → Procedure Trial → Start Trial. Advance using the existing controller or virtual bronchoscope input. Use existing guide branch controls; controller aiming can also select a source branch. GUI feed/retract buttons and unrelated configuration changes are suppressed during trials.
4. Select left main bronchus (segment 1), approach source curve parameter t=0.35 (not necessarily 35% of physical arc length). Release instrument controls, then Mark Target. The target need not be exact: position error, source arc error and optical-heading angle relative to the tangent at t=0.35 are retained. The source engine's clearance gates remain authoritative.
5. Withdraw to segment 0, t≤0.03, release controls and Submit Return. Report return arc error relative to actual starting arc; cancellation and tracking/configuration/video loss are distinguishable from completion. No automatic movement or resetting of the airway occurs.

Sampling uses 20 Hz nominal cadence; path travel sums observed within-segment arc changes without inventing motion through branch transitions or long gaps. A blocked advance is a command count, not a collision count. Shaft states NO_SAMPLED_INTERFERENCE, UNAVAILABLE and other are separated; unavailable is never assumed clear. Minimum reported margin uses only available certified-source shaft observations with finite reported margin. These are geometric evidence, not tissue force, patient clearance or validated accuracy.

## D: local descriptive analysis
Research Review appears from the procedure and alignment pages. Optionally adjust and save the last completed procedure's perceived effort (0 none, 10 maximal); no rating is fabricated for missing responses. The existing session JSON contains manipulationBenchmark, spatialAlignmentBenchmark, bronchoscopyBenchmark, comparativeInteractionResearch and handWorkspace. Each protocol remains separate. Conditions stratify selection by input, reach profile, reading mode and console scale (starting console distance recorded); alignment by input and gain; bronchoscopy by input, gain, steering, insertion profile and diameter. Completed-trial medians are accompanied by attempted, completed and incomplete counts. Missing measurements remain null; no competency ranking or inferential conclusions.

For future experimental comparisons: keep source version, instrument diameter, start offset, panel geometry, posture and instruction consistent; balance condition order, repeat trials, allow rest, record Quest runtime/version, and prospectively define endpoints and handling of incomplete trials. The built-in sequence is fixed; counterbalancing and standardized human-subject study design are not automated. If collecting data from participants, follow institutional ethics and data-governance requirements.

## E: release candidate acceptance
Run from the repository root:
    node tests/hmi10-regression.cjs
    node --check experimental/xr/procedural-immersive.js

53 syntax/pure protocol/static wiring checks passed against the committed source in the development session. The standalone script persists these fixtures for reruns. This is not a full integration suite or a headset test. The developer session could not resolve github.com for local checkout, so no browser build or full repository regression was executed. Production deployment is not confirmed.

Remaining acceptance:
- Desktop browser: existing launch, image/CT workflows, source rendering, all menus and report export.
- Quest 2: near-header clutch release/loss, reach presets, panel restore, no visual overlap; both hand and controller selection; all alignment gains and cancellation.
- Quest 2: verify both procedure modalities, root start, left branch selection, target mark, withdrawal, cancellation, input loss, monitor failure; no motion after tracking loss; confirm guide and endoscope display remain readable.
- Compare exported JSON against observed actions; unavailable clearance not treated as clear; optional effort and incomplete counts preserved.
- Check browser console, frame pacing, memory and display quality on existing deployment. Freeze only after these gates pass.

RC1 source version: R2-HMI10-CDE-RC1. All physical validation flags remain false.
