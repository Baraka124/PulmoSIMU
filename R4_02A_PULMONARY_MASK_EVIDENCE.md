# R4.2A — Native-grid pulmonary candidate and provider-mask evidence

Research-only milestone. This is an algorithmic baseline and inspection package, not a clinically validated whole-lung segmentation or an automatic replacement for the separately provisioned airway provider.

## Pipeline

1. Existing authorized CT normalization and source-hash verification.
2. Existing pinned, isolated TotalSegmentator lung_vessels airway inference.
3. Source-bound pulmonary candidate: native axial low attenuation (<= -400 HU), exclusion of 2D boundary-connected air, six-connected 3D components, at most two components of >= 15 mL and >= 10% of largest component. Bounds and intensity evidence are retained; no interpolation or removal of provider airway voxels.
4. Independent airway component, volume, attenuation, boundary contact and candidate overlap metrics.
5. Candidate NIfTI (if nonempty) and JSON quality report are published with exact SHA-256 lineage, package inventory and authenticated workstation asset inspection.

The candidate may omit dense pathology, include enclosed nonpulmonary gas, join bilateral fields via airway, or be truncated. Component size is a declared deterministic heuristic, not anatomical identification. Overlap is not Dice accuracy, sensitivity or specificity. No clinical navigation, anatomical completeness or solver-readiness claim follows from candidate evidence.

Limits: 60 million native voxels, orthogonal mm grid, dominant superior/inferior axis alignment >= 0.90. If this supplementary stage fails, the existing airway result may remain available with explicitly BLOCKED mask evidence. Legacy cases remain accessible without retrospective evidence claims.

## Research acceptance

Manufactured fixtures test exterior-air exclusion, measured volumes, axis permutations, nonfinite and invalid grids, airway immutability and overlap, truncation, NIfTI roundtrip and package identity. A real CT case requires an explicit authorized HU declaration and provider inference to evaluate airway outputs. The lung-field candidate is only a baseline; R4.2B requires a separately validated and provisioned whole-lung model, left/right mask evidence, reference comparisons and independent clinical review.
