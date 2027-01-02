# PulmoSIMU · UI-F03 — 3D modelling workspace

Date: 2 January 2027  
Engine baseline: [DT.08.7-EF1](PULMOSIMU_ENGINEERING_FREEZE.md)  
Previous presentation baseline: [UI-F02](PULMOSIMU_UI_F02.md)

## UI-only implementation

- Segmentation → 3D now has persistent keyboard-accessible **Objects / Reconstruct / Quality** navigation. The object tree prioritizes built multi-label geometry after a successful construction and puts build controls first when no geometry is available.
- Objects: build all current mask revisions using the original selected sampling mode; distinguish loaded mask drafts from actual reconstructed objects. Actual engine-created checkboxes are organized by anatomical group and retain their original event handlers, structure values and enabled states. One native checkbox per actual reconstructed surface, color swatches from engine labels, exact visible / reconstructed count, independent visibility, isolate, show all and hide all. No object inferred solely from the presence of a mask.
- Native view: original surface opacity, candidate centerline visibility, yaw, tilt and main-stage display controls, plus compact stage buttons that delegate to original full-3D/MPR layout and underlying reset/orbit controls. Opacity is global to the native rendered assembly, not independent per structure. Original CPU projection and rendering-sampling behavior preserved.
- Reconstruct: active-mask surface method and sampling, grouped smoothing/reduction/displacement settings, original reconstruction and comparison controls, original native preview and export gates. Explicitly bring the active-mask CPU preview forward when a native assembly is covering it; delegates to the original native main-stage checkbox, does not alter either geometry or its registration.
- Quality: separate active-mask mesh QA and multi-label native audit reports, original export and integrated verification/contact/hydraulic/graph/network controls, with unreviewed and clinical-withholding language preserved. Motion controls remain accessible in the Objects section, pending UI-F04.
- Anatomy: separate source identity/alignment, existing GLB mesh selector and global opacity, verified crosshair/section controls, source QA/registration and fidelity evidence. GLB source surfaces are still a distinct path, with original source isolation and registration rules; no claim of per-object GLB visibility beyond existing isolation.
- All existing 270 static DOM identifiers and script order preserved. Adapter validates the known top-level control contract before reorganizing. Original control nodes remain under their engine-owned draft or source panel. No engine state, geometry arrays, CT bytes, segmentation algorithms, registration rules, accepted output gates or case identity/mask revision logic changed.

## Engineering verification

Only the original Anatomy Inspector HTML changed (two added asset includes) and two presentation-only files added. All 21/21 frozen-engine acceptance suites passed on Node v24.24.0, elapsed 132.895 s. Frozen engine branch untouched.

## Staged browser acceptance

Staged deployment `dpl_GJ4LzPnDjn93suzc6HdCcbq1LfVF`, code `e8cc8ee2de3e52a22d43a2d8c9290fe568197ca7`:

- Explicit opt-in synthetic native twin fixture, 40×40×28 voxels at 1×1×2 mm. No patient CT. Airway HU threshold -1024…-800 at 25-mm half-width yielded 511 voxels/1.022 mL. Pulmonary vein threshold -700…-500 yielded 26 voxels/0.052 mL. Applied both original proposals.
- Native stride-1 multi-label assembly: 6,352 audited triangles (airway 5,968, vein 384). Two actual reconstructed objects, both initially visible. Isolating vein yielded one visible; hide all yielded zero; show all restored both. Changed native opacity to 40%, readout updated. Full-3D layout expanded viewport to 857×684 pixels; actual mouse orbit changed yaw/pitch from 0/0 to 56/24; reset returned both to zero; MPR + 3D restored original layout.
- Reconstruct active vein at native stride 1: 384 triangles, reported output/mask volume difference -9.29%, zero boundary edges, non-manifold edges/vertices and orientation conflicts. This test is a topology/coordinate engineering fixture, not spatial-overlap, global intersection, clinical or anatomical validation.
- Quality retained native audit: 2/9 labels loaded, 0 applicable conflicting rules, 26 airway/vein face contacts, motion not requested, no paired target/landmark evidence, clinical physiology withheld. Contact audit still a separate original operation. These results explicitly do not establish completeness or anatomy correctness.
- Anatomy source panel with no GLB: selector, crosshair and source section controls remained disabled; original alignment gate visible. Returning to Segmentation restored both native objects. No verified GLB test in this browser.

## Final production acceptance

Code `802e27648c0b66feca1d5ad976b5d01a95089c51`; Vercel `dpl_FRUQrtNentzJixkQpSj2xpe9sPw7` READY, canonical alias confirmed.

- All three UI adapters initialized; 515 unique runtime DOM IDs, no duplicates. Desktop visual review confirmed persistent parent/child tabs and object list first after a build.
- Reproduced both threshold counts and 6,352-triangle native assembly. Airway isolation 1/2, show all 2/2. Rebuilt 384-triangle single-mask preview; explicit bring-forward control hid the native overlay without hiding the draft. Rechecking original native main-stage checkbox restored native assembly. Both QA reports unchanged. ArrowRight and Home navigated and focused the secondary tabs.
- Undo vein edit restored 0 voxels, invalidated both CPU previews, cleared object inventory and reported case/graph/paired field changed. Redo restored exactly 26 voxels/0.052 mL; rebuilding restored 6,352 triangles and 2/2 objects. User-review browser left with both native objects visible.

## Limitations and next phase

This is presentation and workflow work, not new computational capability. The original source-GLB path and per-assembly opacity remain. WebGL unavailable in the test browser; all browser model tests used CPU native RAS projection. No real CT, clinical validation, narrow-device acceptance, independent GLB registration, live case reimport or new XR acceptance. Large-case interaction performance not independently exercised. Native sampling explicitly selected for the single-mask test; original approximation defaults unchanged.

**Complete:** UI-F01, UI-F02, UI-F03 (3/5 UI phases). **Next:** UI-F04 — digital twin and simulation workspace: organize fixed versus paired geometry, motion, reference scenarios, source-linked physiology, boundary conditions, synchronized playback and evidence without expanding clinical admission.
