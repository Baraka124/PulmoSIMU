# DT.08.7-A5.4 — Local native tile runner

## When to use it

The browser's normal native mesh builder retains explicit whole-surface limits, because global mesh/graph/motion QA requires a bounded in-memory object. **Native tiled anatomy** operates independently on one active label and retains native voxel resolution. It does not create an automatically admitted digital twin or replace the original segmentation.

In Anatomy Inspector → Segmentation → Living native anatomy → Native tiled anatomy:

1. Prepare the native tile inventory for the active label. Review dimensions, occupied voxels, active tiles and provably empty tiles.
2. Select a tile or run the small-batch audit (at most 64 active tiles). Enable fixed self-contact and owned neighboring tiles if wanted; it may exceed the interactive compute budget.
3. Save the **offline plan JSON** and **local packed mask** together. They are source/revision/hash bound. Keep them only in the authorized research environment; do not send or upload clinical-derived data elsewhere.

For large inventories, use the local Node runner from the repository. No third-party packages, network access or source CT voxel file are required. Use Node.js 22+.

From the repository root:

```bash
node experimental/anatomy/dt08-native-tiled-cli.cjs PulmoSIMU_tile_plan_<id>.json PulmoSIMU_packed_mask_<id>.bin native-output
```

Add the optional `--contacts` argument to test fixed same-label tile self-intersections and owned cross-tile neighboring pairs:

```bash
node experimental/anatomy/dt08-native-tiled-cli.cjs plan.json mask.bin native-contact-output --contacts
```

Use a **new output directory** on approved local storage; the runner refuses to overwrite an existing directory. If interrupted, the output contains only the completed tile files and no final coverage receipt. Start a new directory instead of assuming incomplete output is complete.

## Outputs

- `plan.json`: recomputed conservative active tile inventory; exact source and current-mask identities.
- `tile_XXXXXX.obj`: native RAS-mm triangle geometry for the tile. OBJ comments associate every vertex with its exact global native lattice edge key. Artificial tile caps are not generated.
- `tile_XXXXXX.json`: individual tile receipt with local incidence and seam counts, mesh checksum and optional contact review. Contact witnesses use merged local triangle index spaces, not global mesh indices.
- `coverage.json`: complete/partial evidence, seam balance, included receipt hashes and contact accounting. No patient physiology.

A completed edge-incidence candidate is not a closed whole-anatomy validation: global vertex-link topology, cross-label contacts, moving geometry, accuracy of segmentation, centerline/junction anatomy, field validity and clinical acceptance remain separate gates. Same-label native tile contact review tests self and higher-ID adjacent tile pairs, with shared indexed vertices welded. This is a fixed geometry test on orthogonal native voxel frames; no continuous collision, solid containment or tissue mechanics.

## Explicit limits

- Up to 250,000,000 native voxels and 100,000 conservative tile grid entries.
- 16 × 16 × 16 owned cubes per tile, clipped at source-support ends; some active tiles may have no mixed cubes.
- Up to 2,000,000 unique seam-edge entries in aggregate; exceeding this makes seam coverage incomplete, with no silent pass.
- Each contact comparison has bounded triangles and narrow/BVH node tests; incomplete contact is reported separately from edge incidence.
- Browser session retains up to 256 individual tile receipts, small-batch inventory limit 64, and the worker has an explicit timeout. Use the offline runner for larger cases.
- Coverage hashes establish computational integrity, not a cryptographic signature or independent ground truth.
- A nonzero runner exit code indicates failure or review/incomplete incidence/contact. Partial artifacts are not proof of acceptance.

## B3 independent reference

The [manufactured boundary reference](https://pulmosimu.vercel.app/experimental/dt08-boundary-reference.html) is intentionally not connected to these native tiles. It uses only canonical manufactured network geometry, fluid properties and boundary targets. No patient anatomy or measured physiologic parameters are accepted.
