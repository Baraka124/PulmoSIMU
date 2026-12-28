# DT.08.4-R1–R5 offline refinement: independent engineering candidate

## Scope and guardrails

The existing hosted anatomy case, receipt, airway/vascular graphs, meshes, segmentation and simulation gates are immutable. This **offline** worker creates a new research-review candidate directory. It does not publish case data, mutate hosted artifacts, generate hydraulic parameters, or unlock DT.08.5. No claims of anatomical validation, self-intersection freedom, clinical suitability, or print certification are made. The normalized input CT and authenticated receipt must already be authorized for the operator. Supply the receipt SHA-256 from the trusted case export, not from an untrusted replacement receipt.

## Run

With the repository's reconstruction Python environment, export exactly the following receipt-bound assets into a private directory, preserving relative paths: `anatomy-receipt.json`, `lung-model/lobes.nii.gz`, `airway.nii.gz`, `atlas/artery-mask.nii.gz`, `atlas/vein-mask.nii.gz`, `atlas/terminal-territories.nii.gz`, `atlas/network-graph.json`, `atlas/territories.json`, `atlas/quality.json`, `atlas/surfaces/quality.json`. Provide the original normalized CT separately. The output directory must **not** already exist.

```sh
python experimental/anatomy/dt08_refinement.py \
  --source PRIVATE_EXPORTED_ARTIFACTS --ct PRIVATE_NORMALIZED_CT.nii \
  --receipt-sha256 TRUSTED_RECEIPT_SHA256 --output PRIVATE_NEW_CANDIDATE_DIR
python -m unittest discover -s experimental/anatomy -p 'test_dt08_refinement.py'
```

- **R1 — bilateral labels.** Quarantine both sides of any shared left/right face, preserving other source labels. Separate uncertainty raster. Candidate blocked if any lobe loses more than 0.5%, remains absent or retains bilateral contacts. These are engineering limits, not anatomical tolerances. No reassignment, fill or source edit.
- **R2 — lower-lobe meshes.** Independent conforming tetrahedral 0.5 iso-surface, no smoothing or repair. The bounded offline budget (2.5 million triangles per mesh) is deliberately separate from the unchanged hosted display budget. Reject acquisition-edge contact, degenerate faces, open/nonmanifold/inconsistent edges or volume error over 2%. Outputs RAS-mm NPZ and optional paired lower-lobe GLB in the existing model frame. Vertex fan and nonincident intersections not assessed; no display integration or printing claim.
- **R3 — network continuity.** Preserve original nodes/edges. Add separate auditable six-neighbour paths only between distinct graph components in the same source-mask component. Short local search limited to 8 mm. Independently blocked tile partitions: at most 40 mm path, only distinct explicit tiles, fragments at least 100 original nodes, shared native 6-component, at most five nearest endpoint trials per fragment pair; record path voxels and length. No joining different masks or inventing a vessel across background. The paths are mask continuity evidence, not validated centerlines, lumen radii, branches, hydraulic edges or artery-vein correspondence. Component fractions use original node counts; cycles and disconnected fragments remain explicit.
- **R4 — territories.** Existing 80 mm distance limit and 2 mm ambiguity margin unchanged. Recompute using degree-one non-seam airway terminals belonging to the largest connected candidate graph, not small disconnected fragments. Output a distinct geometric nearest-seed map, report new, lost and changed estimates. Areas without a qualifying unambiguous seed remain 0. No claim that these are bronchopulmonary segment names, physiological ventilation, or perfusion territories.
- **R5 — regression.** Require receipt and CT hashes, artifact bytes and hashes, matching native frames/counts; reverify source after processing and round-trip all candidate raster outputs. Report includes hashes of derived outputs. Unit tests cover rejection of bilateral over-removal, mesh topology/boundary, source-only paths, physical length cap, tile partition restrictions, territory conservation and NIfTI roundtrip/tamper rejection. Local tests and real-case review are separate from CI; R5 completeness does not mean promotion. If a candidate step remains blocked, inspect its state and do not promote.

## Hand-off

Keep output and source files in authorized private storage. Do not commit any CT, patient identifiers, voxel labels, source graphs, meshes, or case-specific reports. Review separately in a 3D research workflow; live atlas import requires a future authenticated versioned publishing step with clinical and anatomy gates intact. The original DT.08.3/4 graph/root/cycle/source-profile checks remain authoritative.
