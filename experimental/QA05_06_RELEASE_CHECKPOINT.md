# QA.05–QA.06 · engineering acceptance and research baseline checkpoint

Application baseline: `3a956bcebe44386b1a85625b96a817d12c802772`, Vercel production deployment `dpl_GLwU5if9EC9TECCKM5n3qWZvGSiN`. All six workflows at that exact revision completed successfully. Production was observed ready, storage ready, model verified; authenticated access requires a research account. Exact backend deployment SHA was not independently verified. No hosted case or patient record was changed.

## QA.05
Measured native-grid and display workloads use manufactured occupancy/mesh data, not patient anatomy. The five-label 512 × 512 × 150 volume and eight-layer 377,856-triangle GLB exercise the actual native geometry/coupled solver and the display parser/scheduler respectively. Native cases run 800 steps across eight breaths and preserve the source labels. Render scheduling uses a virtual clock; parser timing is not GPU FPS, mesh extraction, cloud latency or target-device performance. The source file was subsequently recovered from the authorized Library: the SHA-256 exactly matches the existing A3.1 manifest. The actual NIfTI reader verifies the real source header, scalar calibration, affine and 3,750 independently checked voxel addresses across all 150 slices; mismatched manifest and truncated data are rejected. Only the already-recorded source identity and aggregate verification evidence are published. No CT, masks, voxel values, account data or private case IDs are added to the repository.

Reproduction from repository root:
- OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/hosted/qa05-native-grid-benchmark.py
- node tests/hosted/qa05-display-budget-benchmark.cjs
- node tests/hosted/qa05-real-source-check.cjs /path/to/authorized/uncompressed.nii

Numerical results are recorded in QA05_06_EVIDENCE.json. The historical CT has no independently established TCIA series correspondence in the repository manifest; source identity is not proof of segmentation fidelity or clinical validity. Matching native lobes and networks, independent anatomical review, target hardware/GPU benchmarks and authenticated end-to-end real-case workflows remain pending. No claim of full operational acceptance.

## QA.06
Preserve the exact already-deployed application revision as a reproducible research checkpoint. The acceptance-evidence commit does not change application assets, solver equations, configuration, or backend. This is not a clinical or full operational freeze. Keep previous publications and hashes unchanged. All new scientific work must branch logically from the checkpoint and be tested against the existing regression evidence. Any numerical change to the model contract requires an explicit new model version.

## Return to Digital Twin
DT.05.1–4 remains the last implemented DT phase. QA.04 reproduced the independent structural stress discrepancy: pulmonary arterial pressure RMSE 2.529741 mmHg and cardiac output RMSE 0.357938 L/min failed their prespecified criteria. Do not normalize these differences away or broaden thresholds. The next corrective development sequence is proposed as:
1. DT.06.1 — structural discrepancy decomposition: quantify contributions of vessel radius, length, inlet/outlet branching, parallel multiplicity and membrane conductance under fixed reference blood volume. Keep display discretization separate from physical topology.
2. DT.06.2 — hydraulic/haemodynamic closure and pressure-dependent recruitment: establish independently checked conservation, pressure-flow curves and explicit plausible parameter ranges; retain model discrepancy and alternative anatomy rather than selecting a topology to force agreement.
3. DT.06.3 — propagate structural uncertainty through reciprocally coupled organ physiology, calibration and longitudinal inference. Distinguish model structure from parameter uncertainty; prevent falsely precise estimates.
4. DT.06.4 — repeat locked forecast and structural stress evaluation at unchanged criteria, check sensitivity and retain failures. Independent authorized clinical data, measurement operators and expert validation remain separate prerequisites.

These are proposed development objectives; none is declared implemented by this record. QA.05 operational evidence may be completed separately without blocking research-only development.
