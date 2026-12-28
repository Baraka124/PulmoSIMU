# DT.08 — authorized provider integration and vascular preflight

Baseline: `93da6ec6251023f5a42ab296a9192562f6c57889` (DT.08.1–3). Real source-derived measurements remain distinct from manufactured numerical tests.

## Source processing readiness

The historical NIfTI remains in the authorized private saved files. Its exact source hash was verified in DT.08.1. No matching five-lobe or airway/arterial/venous labelmap was recovered. It is not independently established that this converted scan corresponds to a particular de-identified NLST series. The local execution environment has neither TotalSegmentator/nnU-Net nor approved model weights/GPU; we have not improvised a segmentation or uploaded the source.

The existing PulmoSIMU research backend was inspected read-only. Its public health/capability endpoints report runtime ready, writable storage, configured research-only intake/normalization/anatomy/physiology, TotalSegmentator 2.13.0 `lung_vessels`, verified provisioned weights, CPU, and kernel-network-denied inference isolation. Research intake is configured for files up to 256 MiB; generic medical ingestion and dispatch stay disabled. This is a readiness observation, **not an inference run** or a clinical/segmentation accuracy certification. The user's approved, de-identified research input confirmation and authenticated owner-scoped case creation are prerequisites. Do not send hospital patient data.

## Host-owned segmentation to DT.08.2–3 bridge

The existing computational-atlas inspector now provides **Digital twin source anatomy**. It uses the authenticated owner-scoped asset transport and current selected case. It retrieves the immutable anatomy receipt, atlas quality, territories and morphometry reports, then independently re-reads only the native lobar labelmap bytes. No normalized CT voxels, external patient data, tokens, or case reports are sent to a different service. The source CT grid/identity is verified by the published receipt; the original normalized CT bytes are **not independently reread**.

The new gate requires matching normalized CT, provider model identity, label hashes, frame, and the complete receipt chain. Each of five source-labeled regions is recounted on its native grid. Independently computed counts, determinant volumes, fractions, bounds, centroids, edge contacts and bilateral-contact state must match published native geometry/morphometry evidence before the source report is released. Missing, stale, inconsistent, revoked, or duplicated assets block the result. Connected-component results are reported by the provider, not independently recomputed. The new flow uses local workers and revalidates the currently authorized case before displaying or exporting results.

From this panel:
- Save the DT.08 source anatomy report and the network receipt JSON (hashes of separately published graph and masks). Graph/network mask bytes are not silently assumed clinically valid; only their receipt-bound availability is listed. Missing source masks explicitly remain unavailable.
- Optionally choose an independent assumed resting gas total and execute the existing unchanged DT.07 conservative profile solver. CT mask fractions distribute this assumption only. All other physiological parameters remain synthetic, not patient-calibrated.
- Save the source graph via the existing artifact list for an explicit DT.08.3/4 local preflight. No automatic flow experiment or remote job is created.

Browser and numerical tests use manufactured fixtures. No actual provider case has been processed or loaded by this change.

## DT.08.4 — vascular haemodynamics engineering preflight

`anatomy/dt08_vascular.py` accepts the verified native source report, exact `network-graph.json`, matching network receipt, and explicit boundary/root/pair parameters. It validates both artery and vein networks independently: receipt lineage, native frame, complete connected acyclic topology, no duplicate/non-native edges, no seam nodes, all distal terminals assigned to one of five lobes. This is deliberately strict; many real source graphs will need additional review, and partial/disconnected/ambiguous graphs remain withheld.

Both roots and all distal vascular terminal pairs must be explicitly operator-attested, one-to-one, same-lobe, with independently assumed positive microvascular resistance. No artery–vein links are created from proximity or source skeleton appearance. If distal source terminals remain unpaired, this full-coverage preflight refuses a result rather than hiding missing coverage. Existing `spatial_twin.graph` computes dimensional EDT-radius geometry factors and `spatial_twin.solve` computes steady laminar flows. Report total arterial inflow, venous outflow, pair flow and lobar conditional flows, equivalent resistance and mass-conservation residuals. No patient-specific perfusion, filtration, recruitment, gas exchange, pulsatility, microvascular anatomy, or clinical diagnosis is established.

### Manufactured evidence

- `node --test tests/hosted/dt08-hosted-source.test.cjs` — 4 tests: published partial network receipt, native label recount, stale/duplicated/missing lineage, invalid geometry and source data tampering.
- `node tests/hosted/dt08-hosted-source-browser.cjs` — isolated browser mock of the authenticated transport, receipt-bound label recount, actual conditional solver replay, no raw CT read and stale authorization withheld. Browser execution is delegated to the existing CI browser workflow.
- `python -m unittest discover -s experimental/anatomy -p 'test_dt08_*.py'` — all 10 DT.08 airway/vascular tests: the 5 new vascular tests independently verify two shared edges in series with five parallel distal circuits, each containing explicit assumed microvascular resistance; perturbation sensitivity; missing/source-inconsistent masks; unpaired/cross-lobe terminals; seam and stale graph rejection. These are engineering-only validation fixtures.

### Next source operation

1. Confirm the exact original CT is approved for private, de-identified research processing, or choose another approved scan.
2. Sign in to the existing research workstation; create one research case with the approved original CT and appropriate HU declaration. Review normalized CT; use **Generate computational anatomy** after the research confirmation. No case is created automatically by this increment.
3. When the case is anatomy-review pending, open its full pulmonary atlas, then **Digital twin source anatomy**. Inspect and save the source report and network receipt. Review source-mask overlays, native lobe boundaries, artery/vein identity, airway coverage and unresolved graph seams.
4. For the airway and vascular research preflights, supply the exported report, graph and receipt; explicitly choose roots, boundary pressures, viscosity and (for vascular) same-lobe terminal pairs and assumed microvascular resistances. Run `python experimental/anatomy/dt08_vascular.py anatomy.json network-graph.json receipt.json vascular-parameters.json`. See code and test fixture for the parameter schema.
5. DT.08.5 coupled physiology follows after verified anatomy and source graph gates. No source-specific resistance parameters are automatically mapped into the existing solver until additional independent evidence supports the connection.

No production backend, model assets, case records or storage configuration modified. Frontend and engineering code only.
