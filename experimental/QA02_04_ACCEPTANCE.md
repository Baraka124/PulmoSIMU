# QA.02–QA.04 acceptance campaign

Baseline: `4b79e4c88c09bccab644e66ccd397f4097a92c31`. All tests are engineering-only and use manufactured data. No clinical validation or patient-specific performance is asserted.

## Correction
The previous Newton iteration in the oxygen-content inversion could oscillate indefinitely between bracket ends near saturation at a valid content of 20.102257371475464 mL/dL (Hb 15 g/dL, PCO2 40 mmHg). Safeguarded Newton now requires a substantial residual decrease; otherwise it bisects the same monotone bracket. The equations, parameter domain, tolerance and model contract are unchanged. Cache keys of all four DT pages and their workers are refreshed together. Existing sealed artifacts are not rewritten; new calculations may differ at numerical roundoff level.

## Reproduction
From repository root:
- `node --test tests/hosted/*.test.cjs` — baseline 78 passed; corrected suite 79 passed, including 306 chemistry round trips.
- `node tests/hosted/qa02-04-acceptance.cjs experimental/QA02_04_EVIDENCE.json` — expanded acceptance matrix; evidence includes actual audit and comparator values.

QA.02: five lobes × airway/vascular resistance perturbation; measured coupled dynamics, joint feedback ablation, mixed half-step check and conservation. QA.03: five lobes × 2 boundary modes × 6 mechanisms × 2 manufactured baselines (source-shaped zero-flow fixture and nonzero synthetic); 120 paired trials plus 120 no-change controls. QA.04: noisy calibration, sparse-information withholding, five-visit replay with conflict rejection, prospective baseline-only prediction against finer-step fixed-bed comparator and alternative network stress. Criteria are research assumptions and should not be read as clinical thresholds.

## Acceptance boundaries
The fixed-bed synthetic comparator shares the model equations. Independent topology stress is retained separately, and pressure/flow structural disagreement cannot be represented as physical convergence. No clinical cohort, independent patient data, validated treatment response, patient-specific anatomical bed, or actual real-world prospective validation is included. Real CT cases, browser usability/performance and clinical validation remain outside this campaign.
