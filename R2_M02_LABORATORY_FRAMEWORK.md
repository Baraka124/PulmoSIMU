# PulmoSIMU Computational Respiratory Laboratory — R2-M02 framework
Status: architectural specification and machine-readable spatial registry. Proposed
dimensions and working names are design defaults, not an as-built or headset-tested
scene. This is the governing framework for R2-M02, not a new milestone.

## Purpose and scope
A single research laboratory accessed through desktop, VR and MR. Four scientific
workspaces share a case identity, provenance, computational engines and reviewed
results. The current procedural engine is retained. No duplicate simulation engines,
separate repository, fabricated patient anatomy or invented physiological values.

## Functional architecture
- Central scientific hub: case/session selection, workflow status, orientation and access.
- Anatomical sciences: native CT, masks, source-linked geometry, measurements and review.
- Computational physiology: steady/transient flow, vascular models, solid mechanics,
  quasi-static FSI and numerical study evidence. Field samples remain distinct from contours.
- Interventional sciences: bronchoscopy, EBUS, procedural evidence and instrument control.
- Biomedical engineering: device mechanics, calibration, contact/haptic research and
  physical integration where supported; no untested hardware compatibility claims.

## Spatial contract
The adjacent laboratory-framework.json is the source of truth for nominal geometry,
room IDs, openings, entry positions and route connectivity. Y-up metres; 16 x 16 m
virtual footprint, 2.85 m ceiling, 3 m central corridor and 1.8 m internal portals.
Actual geometry and collision mesh must be generated from the same registry.
Spawn at entry, walk through actual openings, return to the hub without relaunch.
Furniture is assigned to station zones, never reserved circulation. Doors are operable
or omitted. Existing focus mode is a view state, not another world. No architectural
scale change when anatomical model is manipulated. Virtual boundaries are not
headset guardian or a physical-room collision guarantee.

## Interaction contract
Left stick locomotion; right stick snap-turn; optional smooth turn with comfort settings.
Teleport to registered clear floor regions, validate swept virtual path for smooth motion,
recenter/recover tracking, and use local-floor reference space where supported. Separate
world navigation, object manipulation, UI focus and procedure control. Prevent simultaneous
conflicting grabs or locomotion; release on tracking loss, session end or station change.
Direct interaction near a station, stable ray interaction at distance. Two-hand scaling
only changes display model scale, which is labelled; original physical measurements remain
unchanged. Procedure controls enabled only in matching procedure state. MR uses local
anchored workbench; do not imply detected walls, physical occlusion or collision.

## Scientific and data contract
Select case -> inspect input -> authorize derived computation -> review result -> visualize
or export. XR receives immutable owner-scoped assets after authentication, matching case,
model and output hashes. No bearer tokens in URL, browser storage or logs. No raw source
CT or derived geometry in static assets. Case switch/sign-out/session loss clears private
assets and cancels stale transfers. Distinguish synthetic reference, source-derived anatomy
and numerical results. Preserve RAS-mm source transform, units, provenance and display
transform separately. Each scientific station declares required asset types and review
state, not placeholder computed values. Scientific jobs run on the existing backend; XR
is an interaction and evidence layer, not another solver.

## Visual language
Institutional, calm matte porcelain/graphite/titanium; restrained blue-grey accents,
diffuse luminance, legible signs and instrument labels, consistent typographic hierarchy.
No gratuitous grids, neon, random floating controls, disconnected props or mirrored rooms.
Scale and lighting are fixed to architecture, not model state. Use bounded geometry,
instancing, texture sizes and frame-time measurements on target headset.

## Release acceptance
1. Registry validation: zones, openings, routes, valid floor positions.
2. Desktop inspection: scene and functional station routing, no missing assets.
3. WebXR session and comfort: floor, spawn, locomotion, snap-turn, teleport, boundaries,
   recovery and controller/hand conflict tests on actual headset.
4. Integration: same owner-scoped case, verified asset and source transform, correct units,
   clear on case switch/logout; no patient content in static scene.
5. Scientific and procedural acceptance: preserve existing reference procedure controls,
   load actual reviewed outputs and show missing/unsupported states explicitly.
6. Performance: capture device refresh/frame-time and memory evidence; no presumed FPS.
No actual CT reconstruction or numerical case execution is required to implement the
framework. Release 2 implementation remains pending until scene and integration are built.
