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

### QA.06 — periodic motion and acquisition-aware display
- Coupled assumed example: 8 simulated 4 s breaths, 100 implicit steps/breath, 40% inspiration **effort** duration; actual flow phase can lag effort. Period, cycle count and effort fraction can be edited directly in the coupled draft, and editing invalidates attestation. Legacy requests keep equal inspiration/expiration effort durations.
- Report endpoint differences per lobe (maximum absolute volume and flow); loop is enabled only when both are at most 0.1 mL and 0.0001 L/s. These are technical descriptive tolerances, not clinical acceptance thresholds. No endpoint values are overwritten. The workbench displays the actual final 4 s cycle, not an invented 32 s transient trace. The playback repeats it with an explicit repeat count and adjustable speed only if periodic; transient cycles remain inspectable and playable once.
- Physical Gaussian smoothing and cubic resampling before Lewiner extraction, bounded padded crop and face/grid budgets; the candidate can fall back to less smoothing/native sampling if closure/volume checks fail. Native masks and numerical solver occupancy are unchanged. Display material illumination uses outward normals with the negative-Z visible face; no artificial tissue microstructure. Source slice resolution, lobe-interface gaps, segmentation defects and absent patient-calibrated motion remain limitations.
- Synthetic tests include transient vs periodic endpoint evidence, asymmetric effort timing, conservation, source-mask preservation, real hosted subprocess publication, WebGL playback speed/loop, editable timing and child perfusion workflow. Real research case acceptance is still required.

### UI.14 — task-focused workstation (presentation release)
- Dedicated central Experiments workspace separates the new experiment form from run history; the existing parameter JSON, queue gates, source review and submission handlers are retained, with editable JSON in an explicit advanced disclosure.
- Published respiration results own the Simulation workspace, automatically reclaiming both sidebars; Cases and Case details are independently recoverable. Playback, timeline and view tools are grouped by task, with numerical checks and input evidence available in expandable sections. Existing publication, mask, pressure/flow and periodicity data are not changed.
- Evidence, Workflow and Physiology are separate central workspaces. Case upload is collapsed by default; local signed-out report integrity remains accessible. All existing source/authorization/attestation checks remain.
- Neutral slate/blue design tokens, clear type hierarchy, reduced competing button treatments and responsive layout. Desktop primary canvases tested at 1920x1000 and 1366x768; mobile 390x844 verified for horizontal page overflow and non-overlapping scrollable tabs.
- Actual case acceptance remains separate from the synthetic authenticated browser fixture; no engine or storage deployment is needed for this presentation-only change.

### UI.15 — adaptive docking and workspace geometry

UI.14 used browser-width breakpoints and independent side panels. At narrow widths those panels stacked around the viewer; two open docks could exhaust the available centre width. UI.15 introduces a shared grid with a persistent command row and explicit dock/viewport regions:

- At 1280 CSS px and above: two non-overlapping docks; drag handles, keyboard separators, double-click width reset and browser-local width preferences. Widths are bounded by the viewport.
- At 840–1279 CSS px: one dock at a time with the scientific stage still visible.
- Below 840 CSS px: an open dock temporarily replaces the stage; the command bar and the dock's sticky close control stay reachable. Closing returns to the same active scientific task, not a new experiment.
- Available centre width (container query), rather than only browser width, determines form and simulation layout. On compact widths CT/3D views stack.
- The active task remains visible in the horizontal task bar. Panel closure returns focus to the associated control; Escape dismisses an active menu or focused/compact dock. Reset layout resets panel sizes and preferences. Maximize is the single focus mode; collapsing global chrome does not remove task navigation.
- Atlas tools and atlas report are mutually exclusive when expanded, as are the two command menus. Scientific outputs, source data, review gates, solver parameters, and backend execution are unchanged.

Browser acceptance extends the synthetic end-to-end coupled and cardiopulmonary fixture: wide dock non-intersection, pointer and keyboard resize, direct close/focus return, exclusive docks at 1100 px, 390 px single-panel recovery via Escape, compact canvas fit, header collapse/reset, and existing playback, maximization and continuation paths. Real-case appearance still requires author-side testing on the authenticated deployment.

### UI.16 — phase 1: focused scientific viewing and adjustable split

Simulation has three reversible display modes (Compare, 3D only, Signals only). The original canvases, frame selection, playback and analysis remain mounted; switching presentation does not create an experiment or change values. Compare uses a bounded draggable/keyboard-accessible divider (30–70% anatomy, double-click resets to 58%). Width is a browser-local display preference. Narrow workspaces stack the views and suppress the unusable divider. Existing standalone Anatomy, CT and CT + 3D workspaces remain available.

Synthetic browser acceptance exercises frame preservation, canvas identity, each mode, pointer/keyboard divider resizing and reset, and the complete fluid/respiratory review path. No computational data changes.

### UI.17 — phase 2: contextual instruments, keyboard access and design consistency

Anatomy opening actions appear only in Anatomy and CT + 3D; workflow, evidence, experiment and simulation views retain their own controls. In simulation, frame playback, view mode and lobe selection are shared (including signals-only), whereas appearance, orbit reset, zoom and source-shape display belong to the 3D pane. The signal chart now draws to the actual display/backing-buffer size; it continues to use the exact same frame values and units, not interpolated or altered physiology.

Layout > Keyboard shortcuts (or ?) displays the active workspace's available commands. Brackets toggle the side docks, F toggles visual-workspace maximization, K/Space controls simulation playback, J/L steps frames, R and +/− operate visible 3D controls. Atlas camera shortcuts are scoped to its focused canvas. Editable fields, native controls, modifier chords and modal dialogs retain their own behavior. Reset layout also resets the inner split. Focused task tabs are revealed after width changes. The compact command strip explicitly allocates a full-width case heading.

Common slate/blue control tokens, focus rings, typographic hierarchy, table numerals and atlas/physiology panel surfaces harmonize the hosted workstation without changing research safety content. The synthetic browser workflow tests contextual visibility, shortcut reference, frame stepping, native input protection, playback, drawer toggle, maximize/restore, responsive chart backing dimensions, and compact header geometry. The real source-atlas camera path needs live case acceptance; no new solver or backend deployment is required.

### AR.01–03 — source-aware display geometry, not solver anatomy

- AR.01: measure native spacing/anisotropy, acquisition-face contact, six-connected components and largest-component fraction, native slice-area steps, and native lobar contact faces. Original labels are not corrected or relabeled.
- AR.02: derive five display candidates from one physical-grid envelope, adapt physical low-pass filtering to acquisition spacing, then apply bounded curvature-weighted exterior fairing. Seam and acquisition-cap vertices are pinned. Guard against orientation reversal, non-improving local Laplacian RMS, excessive displacement (0.85 mm), closed-edge or volume errors (>20%), and sampled boundary-center distance errors.
- AR.03: use exclusive continuous ownership on the common sample grid; reject overlap, unassigned inside samples, outside samples and newly introduced grid contact pairs. Record lost sampled contacts and candidate failures; a guarded legacy fallback is clearly labeled. No exact continuous triangle-intersection or observed fissure validation is performed.
- The worker writes a hash-bound quality artifact, validates publication provenance, and the browser validates exact asset identity and the new refinement guards. Historical artifacts remain supported. New coupled mask-derived requests include the server-owned display profile in the request identity so the same physical parameters produce a new result instead of returning an old mesh.
- A collapsed anatomy display review in the result workspace reports profile, partition checks, source sampling, per-lobe volume drift, fairing and acquisition contact, without displacing the primary viewport.
- Synthetic isolated-lobe test: local free-vertex Laplacian RMS decreased from roughly 0.36–0.39 mm to 0.22–0.23 mm across all five lobes; maximum displacement about 0.34 mm. This metric is a mesh irregularity proxy, not clinical accuracy. Tests also cover touching lobes, acquisition truncation and explicit fallback; the synthetic browser flow covers the review report and linked perfusion. Numerical mechanics remain unchanged. Actual CT visual/scientific acceptance pending.

AR.04–06 materials, optional contextual anatomy, and motion/camera refinements are not part of this release.

A manufactured 512 × 512 × 150 acquisition (0.55 × 0.55 × 2 mm, 39.3M voxels) completed shared-partition generation without candidate failures: 509,752 total triangles, five lobe volume differences within 0.44%, maximum fairing shift 0.358 mm, about 5.9 s and 573 MiB peak RSS in the scratch environment (not production timing). 23 R6 numerical tests, 12 hosted JS tests, 3 relevant hosted publication tests and the synthetic browser workflow passed. Two unrelated network publication tests could not be completed in this partial checkout because their pre-existing worker dependencies were missing; full repository CI remains necessary.
