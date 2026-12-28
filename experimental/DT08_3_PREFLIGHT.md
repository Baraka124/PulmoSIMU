# DT.08.3 · Rooted airway geometry to steady flow — preflight

DT.08.1–2 recovered and verified the historical CT but identified the missing native five-lobe and airway masks. **Source-based airflow remains blocked.** This increment closes an engineering step rather than inventing respiratory anatomy.

## Engineering implemented

`anatomy/dt08_airway.py` checks the native atlas graph bytes against a separately supplied source receipt. It cross-checks CT/lobar/airway identities and source grid, requires a complete native graph candidate, non-seam source nodes, native-adjacent unique edges, and a connected acyclic topology. An operator must identify the inlet terminal and attest it; every other terminal must have a lobe assignment, and all five lobes must be represented. Partial, partitioned, cyclic, disconnected or unassigned graphs are rejected. This is intentionally a restrictive preflight, not a promise that a segmented real airway tree will pass.

Reuse existing `spatial_twin.graph` for dimensioned trapezoidal inverse-radius-fourth-power geometry factors and `spatial_twin.solve` for the sparse pressure/flow solve. A single assumed common terminal pressure and explicitly supplied dynamic viscosity/inlet pressure define a rigid, steady laminar model. No compliance, gas exchange, flow-dependent turbulence or dynamic respiratory boundary conditions are modeled. EDT-derived radius remains a geometric proxy; the root and every graph edge remain pending anatomical review. Source graph hashes do not independently establish a correct segmentation.

The output preserves source receipts, terminal coverage by lobe, total and regional flow indicators, equivalent resistance for the specified common pressure head, and conservation residuals. The output is not measured ventilation, predicted spirometry, or clinical validation. No real CT was passed through this gate.

## Numerical acceptance

`python -m unittest discover -s experimental/anatomy -p 'test_dt08_airway.py' -v`

5/5 locally passed on a manufactured 7-node, 6-edge tree using independent analytic series/parallel circuit resistance. One source-adjacent common edge in series with five identical terminal branches in parallel. Each branch has 1 mm length and 0.5 mm radius; assumed viscosity 1.8e−5 Pa·s and pressure drop 10 Pa. The equivalent resistance matches R_edge × (1 + 1/5); each terminal receives one fifth of total flow. Doubling radius yields 16× flow, doubling pressure yields 2× flow. Tests reject stale receipt, missing/partitioned graph, seam, duplicate edges, missing terminal lobes and unattested root. These are manufactured numerical tests, not anatomical evidence.

## Source-data gate

For authorized local files:
1. Use the existing native segmentation-provider pipeline to produce the source-linked five-lobe labelmap and bronchial lumen. Review cross-section overlays and preserve the provider receipt and hashes.
2. Run `node experimental/anatomy/dt08-extract.mjs receipt.json ct.nii lobes.nii.gz > anatomy.json` (same verification as the local UI). The `pulmo.dt08-input/1` receipt includes CT and lobar hashes, explicit acquisition phase (UNKNOWN accepted), fixed native label convention and source attestation.
3. Produce the atlas `network-graph.json` and retain its exact hash; use the explicit source receipt containing `ct_sha256`, `lobes_sha256`, `airway_sha256`, `graph_sha256`, `same_source_attested`. Prepare local boundary parameters with `root_node_id`, `root_attested`, `boundary_basis: ASSUMED_RESEARCH`, `dynamic_viscosity_Pa_s`, `inlet_pressure_Pa`, `terminal_pressure_Pa`.
4. Run `python experimental/anatomy/dt08_airway.py anatomy.json network-graph.json airflow-receipt.json airflow-parameters.json`. Inspect failures instead of filling missing branches or merging tiles by proximity. Do not copy sensitive source reports into the public repo.

Only after source-level anatomical QA and this preflight can we compare this limited resistance model to independent physiological measurements, assess flow-dependent corrections, and decide whether any source-based regional airway resistance belongs in the coupled model. DT.08.4 (arterial/venous haemodynamics) remains the subsequent scientific phase; it is not implemented by this preflight.
