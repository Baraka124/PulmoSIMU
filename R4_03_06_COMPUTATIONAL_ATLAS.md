# R4.3–R4.6 — Source-bound computational anatomical atlas

Research-only software, not clinical segmentation, image interpretation, navigation or print certification.
This extends the existing R4.1–R4.2 model and airway pipeline rather than replacing its airway geometry, physiology or XR laboratory.

## R4.3 — Native pulmonary territories

- Five provider lobe volumes, native voxel bounding boxes, RAS centroids and scan-boundary flags.
- Exact native shared-face area for all ten lobe pairs (anisotropic physical spacing). A uint16 bit-map records adjacent interface voxels; each pair's bit is in territories.json. Interfaces are not independently seen fissures; cross-bilateral contacts are flagged.
- Candidate terminal territory ownership: only unrooted degree-one airway skeleton samples lying within the corresponding provider lobe and not at a tile/acquisition seam. Native voxel centers receive the nearest same-lobe terminal seed within 80 mm, provided its nearest-two distance margin exceeds 2 mm. Zero is unresolved. No forced filling, no anatomical segment names, no ventilation or functional claims. Distances are Euclidean, not geodesic or flow distances. Coverage, ambiguity and physical volume are reported per lobe.
- terminal-territories.nii.gz is uint16 with seed IDs recorded in territories.json.

## R4.4 — Vascular reconstruction

- Exact separately inferred arterial and venous masks, copied from the existing isolated lung_vessels provider and hash-checked against existing regional artifacts when available.
- Full-grid face-connected component counts, physical volume, lobe overlap, artery/vein overlap and airway overlap. No algorithmically invented capillaries, perfusion, flow direction, or arterial-venous connections. Missing masks are explicitly blocked.
- Native skeletons and EDT radius proxies, branch chain lengths and cycles; no silent pruning.

## R4.5 — Common anatomical graph

- Independent airway, artery and vein networks with namespace-local IDs, original native IJK and RAS mm coordinates, edges, branch chains, component and cycle evidence.
- Full tight crop where the existing skeleton engine's 8-million-voxel budget permits; otherwise exact nonoverlapping native tiles, max 64. No graph edges added across seams. Seam candidates are excluded from territory generation. Blocked tiles, represented voxel counts and partial states are reported.
- Direct lobe samples and dominant branch association (>=80% of branch nodes). Nearest same-lobe airway/vessel samples within 10 mm form proximity records only, not graph connectivity. Equidistant candidates remain unmatched; capped relationships explicitly flag truncation.

## R4.6 — 3D, XR and additive-manufacturing candidates

- Each of five lobes, airway, artery and vein can produce a source-derived surface. Lewiner marching cubes at 0.5 on a tight native crop with one-voxel zero pad; no smoothing, decimation or repair. Mesh audit: boundary/nonmanifold edges, orientation, vertex-fan manifoldness, area, volume discrepancy, scan-edge contact. Independent layer failure remains explicit.
- Named multi-mesh GLB, shared right-handed metric transform (X=R, Y=S, Z=-A), one common center and reversible RAS mapping. Up to 600k faces per layer and 1.8M faces aggregate.
- Binary individual STL candidates in RAS millimetres only for closed oriented manifold surfaces with positive signed volume. STL has no inherent unit declaration. No self-intersection test, no print certification, no artificial closure concealment.
- Owner-scoped workstation inspector: independent layer visibility, orbit/zoom and optional WebXR stereo viewing at 1:1 metric scale in a local reference space. No clinical navigation, controller workflow or real headset certification. Browser GLB parser is bounded and rejects duplicate/mismatched structures. WebXR requires a supported secure browser and direct user action.

## Publication and validation

New case reconstruction authorization includes the atlas profile; older completed/queued cases preserve exact prior scope. The worker uses only provisioned model results and normalized CT frame. A source-linked atlas quality report and source inventory are verified within the immutable parent anatomy receipt. Supplementary worker or package-budget failure writes an explicit BLOCKED report and preserves the existing airway package. No request-time downloads or new model weights.

Manufactured fixtures verify physical face-area counts, ambiguity and seam exclusion, source-aligned graph samples, no inferred connectivity, GLB metric frame and STL bytes, integrated NIfTI/mesh publication and source-hash tampering. Real scan/model inference, clinical comparison against annotated references, on-device headset testing, and print engineering verification are separate outstanding acceptance gates.
