# R2 Clinical XR RC3 — stable bronchoscopy station

## Why this iteration
Operator feedback: joystick dependence, excessive spatial windows, panels moving out of view, disappearing patient/equipment and peripheral video pixelation. The previous production deployment was verified on an older pre-HMI revision; the operator did not confirm testing RC2. These are code-level corrections, not verified headset outcomes.

## Evidence-informed reference design
- [ERS/ATS statement on interventional pulmonology](https://publications.ersnet.org/content/erj/19/2/356.full): access around examination table, appropriate equipment placement, video observation and monitoring.
- [Guidelines for Diagnostic Flexible Bronchoscopy in Adults](https://pmc.ncbi.nlm.nih.gov/articles/PMC6681731/): dedicated procedure suite and essential monitoring/resuscitation equipment.
- [Equipment and procedural setup for interventional pulmonology procedures in ICU](https://pmc.ncbi.nlm.nih.gov/articles/PMC8411166/): operator position and endoscopic image orientation, monitors in the operator's field of view.
- [Flexible Bronchoscopy](https://journal.chestnet.org/article/S0012-3692%2815%2933707-7/fulltext): supine or semi-recumbent positioning.
- [Meta WebXR Hands](https://developers.meta.com/vr/documentation/web/webxr-hands/) and [WebXR Hand Input Module](https://www.w3.org/TR/webxr-hand-input-1/): joint poses, physical input sources and system-reserved gestures.

The chosen setup is a head-end supine reference, not a universal clinical protocol. The trolley and adult manikin are synthetic authored geometry. The reference tracheal entry is retained; no reconstructed larynx, calibrated physical scope, sedation, actual vital signs, real tissue contact or clinical competence is inferred.

## What changed
- AUTO input preference chooses ready hands rather than rejecting them merely because controller gamepad objects remain listed. Explicit HANDS and CONTROLLERS alternatives. No automatic modality changes during trials. Controller commands require fresh tracked controllers; near instrument pinch wins over distant ray UI; hand rays are independent of controller slots and mapped by handedness. Default pinch/wrist steering, optional grasp/thumb lever and relative virtual roll, left pinch shaft feed; visible capture rings. Tracking interruption releases commands; parked virtual handle remains available. Hand tracking itself depends on Quest/browser runtime and settings.
- One near-reach console, fixed primary endoscopy monitor with three integrated controls and optional EBUS screen only when enabled. Branches replace the page inside the same console; no lower guide window in immersive VR. Minimized console replaced by one open-controls tab in its own location, not a second visible menu. Research tools retained on subordinate pages. Campus secondary screens do not mirror the primary image during VR procedure.
- Procedure entry attempts to place the supine manikin and bed with the head end toward the operator, subject to existing source/room/operator gates. Bed/trolley details, stable head-end anchored equipment, no internal-view hide state in routine patient toggle. Recenter uses the bed axis and is rejected outside the operator zone. Source geometry/airway motion unchanged.
- Monitor last successful source frame retained with PAUSED label when stale; insertion is gated on fresh video; no failed render is presented as a valid frame. Requested headset framebuffer scale 0.90 instead of 0.78 and fixed foveation 0.15 instead of 0.35. HD source default and manual FULL HD/COMFORT choices retained. CPU cadence governor retains selected pixel dimensions. Greater framebuffer cost requires physical performance assessment; no GPU/optical display measurement.
- Actual scope is still the original certified reference path and same-context offscreen render. No mock endoscopy, invented clinical vital signals, or extra room.

## Verification
Existing 64 HMI and 20 XR quality fixtures retained; added 79 clinical XR fixtures (16 visible-lane combinations, head-end bed/cart pose cases, input arbitration, local grip regions, branch UI and stale-frame state). Tests are pure/static integration checks, not rendered headset verification.
Run:
    node tests/hmi10-regression.cjs
    node tests/xr-quality-regression.cjs
    node tests/clinical-xr-regression.cjs

## Physical acceptance (Quest 2)
1. Use the actual RC3 preview and reload. Enter reference VR; verify the new procedure home shows NAVIGATION, INPUT & HANDS, SCOPE / OPTICS, PATIENT & BED and research tools. Ensure patient/bed stays visible as you turn your head.
2. Open INPUT & HANDS, select AUTO. Set controllers down and show both open hands. Expect 2 HANDS READY and HANDS; if not, check headset hand-tracking setting and report the exact status. Use explicit HANDS if necessary. Pinch right handle, rotate wrist gently, left pinch near shaft ring and feed/withdraw; release and repeat. Do not rely on joystick for scope feed.
3. At a junction choose a labelled branch on the same console; verify no extra guide screen appears. Test closing/reopening and recenter from the head end. Enable EBUS only when needed.
4. Inspect the endoscopy image centrally and peripherally; test HD then FULL HD, noting sharpness, latency and any frame drops. Monitor stays on cart, not a floating HUD. A paused or unavailable source must be visibly labelled.
5. Turn head and return, temporarily interrupt hand tracking, and switch to controllers; confirm no unexpected motion, menu relocation or lost patient state. Export local session report for comparison. Full browser execution, headset performance and final freeze remain pending.
