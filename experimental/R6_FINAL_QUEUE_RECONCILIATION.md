# R6.F43–F51 · original queue reconciliation and freeze candidate

Recovered from the 14–19 December 2026 development plan: F43 pulmonary
pathophysiological modelling; F44 regional physiological abnormalities;
F45 virtual physiological interventions; F46 anatomical realism/rendering
quality; F47 anatomical manipulability; F48 workstation integration; F49
numerical verification; F50 performance optimization; F51 system-wide
consolidation. The plan was to stop feature development and test after F51.
The user paused after F42 for usability testing; subsequent QA, UI, AR, LL,
C, PM and DT releases addressed this backlog in a different order.

Baseline for this reconciliation: main revision 54314fb7ae6e52dbcfd6f7708b389fc8c08852f5.
All six push workflows on that revision concluded successfully (scientific
acceptance, workstation transport, experiment checks, release checks, hosted
runtime and worker regression). This is CI evidence, not production
deployment or clinical validation.

| Original objective | Implementation evidence | Disposition and residual evidence |
| --- | --- | --- |
| F43 pulmonary pathophysiological modelling | LL.21, LL.24–25; PM.26–35; DT.02 | Research mechanism hypotheses implemented; no validated disease models or severity inference. |
| F44 regional physiological abnormalities | LL.11–15, LL.21–22; DT.02 regional resistance, hypoxic feedback; five-lobe maps | Lobar research perturbations implemented; finer named, measured sublobar physiology remains unestablished. |
| F45 virtual physiological interventions | LL.21–25; F45 paired reference extension in existing regional laboratory | Compare two independent assumed factor sets under identical V/Q boundary and gas model. Not a time-dependent intervention solve, therapy efficacy, dose or recommendation. |
| F46 anatomical realism/rendering quality | AR.01–14, C.02; source-bound layer rendering | Research display implemented; actual segmentation fidelity, full thoracic structures and registered motion need independent review. |
| F47 anatomical manipulability | UI.15–19; LL.01–05, LL.16–18, LL.23 | Layer isolation, orbit, camera and source-chain review implemented; live hardware usability and physical instrument acceptance remain open. |
| F48 workstation integration | UI.14–35, LL, C, PM and DT native routes | Integrated navigation and independent research labs, not universal physiological solver fusion. Confirm authenticated production and concurrent state recovery. |
| F49 numerical verification | AR.13–14; C.03, C.05; PM checks; DT.05.1–04 | Verified research contracts; raw alternate vascular topology still fails PA pressure and cardiac output criteria; no independent cohort evidence. |
| F50 performance optimization | C.04 display budget and performance diagnostics | Bounded display scheduling tested; representative real CT/device/backend performance not yet measured. |
| F51 system-wide consolidation | C.01–05, DT.05.1–04, this reconciliation | Software freeze candidate only after current commit CI and operational acceptance; no clinical freeze. |

## F45 paired reference extension

The original laboratory compared only the neutral factor set to an altered
scenario. Pin the current solved factors as an immutable local reference,
then edit the alternative factors and recalculate both with the same source
and selected boundary assumption. Restore neutral reference independently.
Changing the comparison mode recalculates both against the same selected
boundary; it does not preserve old numerical outputs. Exports retain both
factor sets, reference kind, the common source and comparison version.
A saved reference is local to the mounted laboratory, not persisted clinical
data. Authorization checks and map invalidation remain unchanged. The source
and task solver results are not overwritten. The default comparison remains
backward-compatible. This is a reduced-order virtual physiological
counterfactual, not an actual intervention or disease trajectory.

Local LL.21–25 and F45 unit suite: 7/7 passed, including a nonneutral paired
comparison, no-change control, two boundary assumptions, conservation,
invalid input, and input immutability. Browser test extended; actual CI
result must be checked for the commit containing this record.

## Finite operational acceptance gate (before further feature expansion)

Record commit, deployed frontend/backend revision, test date, scope, operator,
and disposition for each item. Use only manufactured or appropriately
authorized cases. Do not equate missing evidence with a pass.

1. Confirm production frontend revision and backend compatibility; confirm
   root launch, sign-in/sign-out, owner-bound case/artifact access, and recovery
   from refresh or API failure. No real data need be transmitted for CI.
2. Open an existing authorized research case. Check source CT/mask identities,
   independent layer isolation (lung/lobes, airway, arteries, veins), camera
   controls, panel docking, no overlapping UI, and recovery on switching cases.
3. Reopen or produce an explicitly reviewed coupled result; check periodicity,
   actual frame timing, stable layout, scrubbing, geometry/source toggles,
   and exact synchronized perfusion/gas exchange. Record screenshot or export
   of failures, not assumed scientific success.
4. Exercise regional physiological comparison: neutral case, pinned impaired
   baseline, changed factor alternative, restoration, audit export and correct
   labeled scenario-minus-reference visualization. Check stale results cannot
   be exported or overlaid after changed parameters/authorization.
5. Exercise PM and DT research labs: fabricated reference, time-step and
   structural sensitivity, reciprocal feedback, inverse fit/holdout,
   longitudinal replay, prospective fixed-bed protocol and alternate
   structural stress. Confirm failure is retained, no clinical claims.
6. Measure display and engine timings for an approved representative case on
   target hardware; record dataset dimensions, runtime, CPU/GPU/device details
   and actual limits. Physical Quest acceptance and calibrated instrument
   validation remain separate evidence gates where used.
7. Record exceptions and corrections. Only freeze the software baseline when
   CI and the relevant operational acceptance checks are complete; if a
   defect is observed, fix it narrowly and retest. Do not start a new feature
   sequence by default.

## Explicitly outside the software freeze

Patient-specific calibration, independent expert anatomical review, clinical
measurement operators, external physiological benchmarks, cohort/longitudinal
validation, model discrepancy and governance require independent evidence.
The fixed DT vascular bed removes display-dependent coefficient changes, but
does not validate the underlying assumed microvascular topology. No
therapeutic, prognostic, diagnostic or regulatory claim is implied.
