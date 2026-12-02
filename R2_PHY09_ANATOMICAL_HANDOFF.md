# PHY09 — Reviewed reconstruction-to-physiology coupling

No change to the immersive UI, hosted service routes, database or production application configuration. This is a local research workflow around existing mathematical solvers. It does not reconstruct a CT itself.

Inputs: the original processed CSV, its exact standard workstation measured-boundary JSON export, and a previously generated source-linked steady-airway experiment directory containing the flow manifest and network. The source CSV is parsed again using the real workstation implementation; the native interval integration is recomputed and must exactly match the exported boundary. The network size, digest, selected branch IDs, resistance values and source identities are checked. Original CT/mask bytes are not independently rehashed by this adapter.

Inspect:
```bash
python experimental/anatomy/measured_anatomical_workflow.py inspect --csv recording.csv --boundary measured-boundary.json --parent steady-result > inspection.json
```
Copy the review_template object into review.json. Choose a terminal node after reviewing the reconstruction; select +1 or -1 flow sign, declare UNPAIRED_RESEARCH or OPERATOR_DECLARED_MATCH_UNVERIFIED, describe parameter basis, explicitly supply pressure waveform(s) on the same grid and any justified compliance/initial-pressure/quadratic-loss parameters, and attest only after review. No automatic anatomy matching or pressure inference. An injection node cannot also have prescribed pressure. The underlying solver checks graph components and terminal conditions.

Solve:
```bash
python experimental/anatomy/measured_anatomical_workflow.py solve --csv recording.csv --boundary measured-boundary.json --parent steady-result --review review.json --output new-result
```
Output contains the verified measured boundary, the completed operator review, the actual transient result package including NPZ and display trace, and a content-bound measured-anatomical-experiment manifest. Writes are local and atomic; source and review identity rechecked after execution, underlying solver verifies parent integrity. Imposed flow reproduction is not independent validation. No clinical navigation, subject match certification, sensor calibration or reconstructed-geometry certification. The example test uses a manufactured two-branch network and synthetic CSV, not a CT or patient data.

The worker regression discovers test_inf09_measured_anatomical.py automatically. Real anatomical experiment acceptance remains dependent on the operator supplying the original CSV and reviewed source-linked reconstruction package.
