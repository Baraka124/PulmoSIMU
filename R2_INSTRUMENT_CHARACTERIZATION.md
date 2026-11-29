# Experimental instrument characterization
Separate fit and holdout trials using effective linear clamped-free compliance, with signed static loads, declared zeroing, SI units and small-deformation limits. Bending fits y = F L³/(3 EI); torsion fits θ = T L/GJ through the origin. Least squares estimates inverse rigidity from fit rows only; residuals for independent supplied trial IDs are calculated without refitting. Review thresholds are operator-specified and justified, not device or clinical limits. Holdout outside fitted length/load range fails review. No sensor authenticity, independence, calibration or patient validation is established by software. Manufactured example is clearly distinguished. Reports are local browser files; no upload, hardware commands, or application of coefficients to the live scope.

## JSON contract
schema: pulmo.instrument-characterization/1
provenance: source (EXTERNAL_BENCH_REPORTED or MANUFACTURED_BENCHMARK), deviceModel, instrumentId, fixtureId, sensorId, operator, measuredAt (ISO date), method.
zeroed: true; quasiStatic: true; fixture: CLAMPED_FREE; units: SI.
reviewLimits: bendingRmseM, bendingMaxErrorM, torsionRmseRad, torsionMaxErrorRad (positive), rationale.
trials: array of independent declared trial IDs; each has trialId, kind (bending or torsion), partition (fit or holdout), lengthM, samples [{load,response}]. Bending load N and response m; torsion load N·m and response rad. Each kind/partition must include zero and both load signs. Maximum 64 trials, 20,000 samples; browser import 4 MiB. Example available from the workstation. For real acquisition replace all synthetic provenance and samples; do not relabel manufactured measurements.

Limitations: homogeneous effective rigidity, no hysteresis, axial shear, large rotations, contact/friction, tendon actuation, uncertainty propagation or physiological modelling. Data need independently acquired holdout trials, calibration traceability and uncertainty analysis before use in a coupled model. Numerical tests executed in isolated JS; browser and physical bench acceptance pending.
