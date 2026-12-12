# UI.13 acceptance protocol — research workstation
Status: acceptance candidate, not scientific or clinical validation. No real patient uploads.
## Automated checks
Run node --check on hosted-workstation.js and hosted-atlas-view.js; run node --test experimental/anatomy/test-ui13.cjs.
## Authenticated browser acceptance (not executed automatically)
| ID | Action | Required observation |
|---|---|---|
| A01 | Sign in, select 7f682fe8 | Correct active case; no cross-case data |
| A02 | Open atlas; toggle panels and focus | Canvas retains camera and does not shrink vertically |
| A03 | Open/close report, CT, physiology | Canvas persists, no overlay trapping |
| A04 | Isolate airway, restore, change opacity | Correct source layers only, missing lobes explicit |
| A05 | Load CT preview, choose linked slice | Highlight matches native index; no unverified pixel overlay |
| A06 | Measure two visible surfaces | RAS points and mm straight-line separation; hidden/clipped surfaces excluded |
| A07 | Select failed and blocked cases | Distinct diagnostic advice, retries bounded, history scoped |
| A08 | Search assets, export evidence | Correct case artifacts, no silent validation claim |
| A09 | Inspect experiment prerequisites | Missing inputs block queue; no launch without explicit research review |
| A10 | Run an approved benchmark experiment | Actual server result, numerical checks and provenance; do not infer clinical validity |
| A11 | Compare performance/balanced/detail | Resolution changes, camera retained; CPU submission not GPU timing |
| A12 | Switch cases/sign out | Viewer disposed, no stale case or session diagnostic data |
| A13 | Repeat at 1280×720 and 1920×1080 | Controls accessible, canvas usable, no unintended overlaps |
## Scientific gates still open
Pixel-level CT masks, arbitrary slice navigation and crosshair registration; solver benchmark and anatomy validation. Record actual observed outcomes and screenshots, never mark unexecuted tests passed.
