# PHY07 — Cross-language solver handoff acceptance
Runtime frontend and backend files remain unchanged from 88431d5. This revision adds only test automation and documentation.

Manufactured CSV in the processed CPAP schema is parsed by the actual JS importer, segmented, transformed into volume-conserving backward-Euler interval means, and exported as the existing unattested solver draft. The actual Python steady and transient workflow runs on a manufactured circular branch with explicit synthetic boundary conditions; incomplete draft rejection, output hashes, signed flow, integral preservation and numerical residuals are checked. Actual Python-generated transient-trace.json is consumed by the existing JavaScript comparator. Same-input forced-flow comparison is a transport check, not independent prediction or calibration; interval means differ from instantaneous native samples. No patient data, real CT, subject association, pressure conversion into alveolar pressure or clinical validation. No hosted job submission.

## Real experiment prerequisites
1. Select original processed-data CSV in the canonical physiological workstation, review units and missing values and choose a continuous breath candidate. The original source SHA-256 must accompany the boundary.
2. Select a reviewed, authorized airway reconstruction and its verified steady-flow network in Computational cases. Inspect branch and node IDs, topology, pressure references and explicit terminal conditions. A downloaded public recording and unrelated CT do not form a patient-specific model.
3. Export measured flow boundary and incomplete draft; specify justified resistance/geometry, pressure references, compliance and initial conditions where required; review flow sign, alignment and provenance. Do not equate Venturi throat gauge pressure with alveolar pressure. Attestation requires an operator's actual review.
4. Execute the existing transient solver, retain its manifest and full NPZ, and inspect numerical residuals. Export the bounded display trace for local comparison. Report dependent input reproduction separately from holdout validation.
5. For physical comparison use independently calibrated observations and explicit clock alignment, not an assumed identity mapping. A real case and the original CSV are required for experimental acceptance. Physical Quest testing remains separate.

## PHY08 — Local original-recording benchmark

The existing worker CI now runs the cross-language fixture (the standalone initial workflow failed before allocating jobs). For an original processed CSV on a local clone, install requirements-registration.txt in a Python environment, ensure Node is present, and run:

```bash
python tests/hosted/physiology_solver_bridge.py --csv /path/to/recording.csv --output /path/to/new-benchmark
````

This selects the second threshold candidate, prepares a conservative flow input, executes the exact steady and transient workflow on an explicitly assumed circular branch, and keeps the local source summary, input boundary, original unattested draft, actual solved package and comparison summary. It never writes to the source file or uploads data. No measured pressure is imposed; no compliance, actual reconstruction, subject association, calibration or independent model validation. Source SHA-256 is checked again after the solve. Output is published only on successful completion. The generated benchmark artifacts must not be interpreted as anatomical or clinical data: the source hashes in the manufactured geometry are placeholders. For real research use a separately reviewed anatomical network and the hosted case workflow instead.
