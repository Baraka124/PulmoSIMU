# DT.06.1 — structural discrepancy diagnostic

**Research engineering checkpoint; not clinical validation.** Baseline:
`297e472cfe47e8cdd73ec5bd968e258c40e777b1`. Production forward equations, the
fixed physical eight-grid bed, and locked DT.05 endpoints are unchanged.

## Reproduce

From repository root, using Node.js:

```sh
node --test tests/hosted/dt06-structure.test.cjs
node tests/hosted/dt06-structure-evidence.mjs > experimental/DT06_1_EVIDENCE.json
```

Canonical seeds: 2317, 2346, 2375 (the original QA.04 cases).
Additional illustrative sensitivity seeds: 101, 997, 4099, 7927, 12011, 65521.
Five lobes per seed, two distinct generated graphs per lobe (90 graphs).
All frozen edge resistance solves use a 15/6 mmHg inlet/outlet boundary,
zero external pressure, and time-independent recruitment. This is a diagnostic
reference, not the complete time-dependent coupled circulation.

## Findings

| Quantity | Result |
|---|---:|
| Canonical aggregate conductivity ratios (4/8) | 1.48246, 1.53598, 1.43805 |
| Range across nine seeds (4/8) | 1.43805–1.59460 |
| Geometric mean across nine seeds | 1.52615 |
| Lobar scaled hydraulic ratio range | 1.37757–1.69081 |
| Lobar unscaled unit conductance ratio range | 0.47009–0.61495 |
| Lobar continuous parallel scale ratio range | 2.66855–3.01886 |
| Aggregate membrane area/thickness index ratio | 0.92685–0.95894 |
| Maximum frozen relative mass residual | 1.904e-9 |
| Maximum frozen relative power residual | 9.524e-10 |
| Maximum frozen relative internal nodal residual | 5.326e-10 |
| Maximum frozen/native reference relative mismatch | 1.630e-9 |

The smaller representative network conducts less flow at the unit-bed level,
but receives approximately 2.7–3.0 times the continuous parallel scaling to
preserve the same assumed lobar capillary blood volume. This reverses the unit
conductance difference. The membrane index changes much less than hydraulics.

## Attribution method

The current scaling is exactly assumed capillary blood volume divided by
representative capillary volume (after unit conversion). Each edge resistance
is represented as native length / native radius^4 times an effective frozen
law factor incorporating the solved distension, viscosity and recruitment.
For each lobe, common class geometric means are calculated symmetrically
from both beds. Native or common means are toggled for radius, length,
and frozen law factor while retaining graph connectivity and within-class
variation. Every one of eight frozen unit networks per graph is re-solved and
audited. The fourth factor toggles native or common parallel scaling. Log
ratios of aggregate conductances use the SUM of the five lobar flows at a
common head, not an average of lobar log ratios. Shapley values average across
all factor orders, and exactly close with the common-factor baseline residual.

| Mean log-ratio term, nine seeds | Multiplicative equivalent |
|---|---:|
| Continuous parallel multiplicity +1.03927 | 2.82716 |
| Class mean length -0.33161 | 0.71777 |
| Connectivity AND within-class heterogeneity residual -0.27436 | 0.76006 |
| Class mean radius +0.00742 | 1.00745 |
| Frozen effective law -0.01798 | 0.98218 |
| Total +0.42275 | 1.52615 |

These are algebraic, order-averaged attributions, not causal or physically
realizable interventions. In particular, the residual is NOT pure topology.
The effective law is frozen at one pressure boundary, not a pressure-response
curve. The sample of seeds is illustrative, not a population distribution.
The capillary class accounts for roughly 99% of reference dissipation in
these assumed geometries, which is not an in-vivo estimate.

Membrane terms separately factor exactly into capillary wall area, eligible
wall coverage, assigned fraction, area-weighted reciprocal thickness and
parallel scaling, for each lobe.

## Next phase: DT.06.2

Design a pressure-dependent, independently audited hydraulic closure.
Retain the original eight-grid fixed-bed comparator and structural stress
test; do not fit to held-out QA.04 outcomes or change acceptance thresholds.
Preserve positive conductance, mass, power, and volume constraints. Assess
pressure-dependent recruitment/distension across generated structures and
the consequences of the volume-based scaling. Carry residual topology
uncertainty explicitly rather than hiding it in a fitted factor. DT.06.3
will propagate uncertainty through reciprocal physiology; DT.06.4 retests
the pre-existing locked criteria. Patient-specific and independent clinical
validation remain outstanding.
