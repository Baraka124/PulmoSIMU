# PulmoSIMU — UI-F04 / UI-F05 acceptance and freeze

Date: 2027-01-02. Scope: research-engineering user-interface release, not approval for clinical use.

## Baselines

- Immutable computational engine freeze DT.08.7-EF1: `freeze/dt08.7-ef1`, commit `772604a5fa8dd11b470635b45c0696904804db5a`.
- Pre-release main: `f8680f1cc461c93ad35b114d3b3857c5d5785666`.
- UI release source: `4989a721523331f84603d833f4d191dd46289d13`.
- Production deployment: `dpl_GEGDjLDwKX7jA6y99zqCKXM4eWXX`, READY, canonical alias `https://pulmosimu.vercel.app`. Documentation-only follow-up does not alter deployed code.
- UI-F01, F02 and F03 completed previously; F04 and F05 close the five-phase planned UI sequence. Zero planned UI development phases outstanding. Freeze is a reproducible engineering snapshot, not a clinical validation or a guarantee of defect-free production operation.

## UI-F04: Simulation and digital twin workspace

- New [simulation entry point](https://pulmosimu.vercel.app/experimental/simulation-workspace.html) links source-linked Anatomy workstation, hosted workstation, independent cardiopulmonary models, manufactured reference experiments and living reference. Clearly distinguish source case, synthetic fixture, independent model and reference experiment.
- Motion task navigation organizes motion, airway flow, physiology, mechanics and optics around existing evidence and admission gates. Linked native controls, phase and audit readouts, and return navigation stay within the loaded case; opening the independent hub uses a separate tab to preserve in-memory case state. No new model coupling, physiology, algorithm, or claim of patient-specific calibration.
- Existing clock, phase playback, failure/withholding, export and evidence receipt controls remain authoritative; reference tools do not grant patient-specific admission.

## UI-F05: Harmonisation and acceptance

- Shared charcoal/mineral-green presentation on the local anatomy and hosted workstations, digital twin laboratory and seven DT08 reference/playback pages. Original visual design, inspired by professional segmentation workflow patterns rather than a copied proprietary interface.
- Consistent navigation, primary actions, focus indication, readable admission/withholding states, viewport and panel sizing, grouping and responsive styles. Hosted signed-out dock overflow corrected (1363 px viewport: 224 / 819 / 320 px columns, scroll width 1363).
- Exactly 13 code paths changed relative to pre-release main: shared CSS, UI adapter, simulation hub, two workstations, digital twin laboratory and seven reference/playback pages. No frozen engine file edited. All original DOM IDs, control attributes and original script sequence preserved; UI adapter appended. Inspector 270 static IDs and 518 unique runtime IDs, zero duplicates. Hosted 116 and lab 31 original IDs retained. Node syntax verification passed.
- All 21 frozen engine regression suites passed (136.587 s).

## Observed acceptance evidence

Staged browser and production checks, with synthetic-only fixtures:

| Workflow | Observed engineering outcome |
|---|---|
| Source identity / segmentation | Explicitly synthetic 40×40×28 volume, 1×1×2 mm spacing; threshold airway 511 voxels/1.022 mL and vein 26 voxels/0.052 mL. Repeated counts in production. |
| Native assembly | Stride 1: 6,352 audited triangles (airway 5,968, vein 384). |
| Motion / guards | Synthetic contraction fixture: SAMPLED_PREVIEW_ACCEPTED, 9,532 spatial samples × 5 phases in staging. Production phase 100%: minimum sampled Jacobian 0.72900; maximum displacement 2.10 mm; airway and vein volume ratios 0.72900. Phase controls gated until audit, playback changed phase in staging, navigation stopped playback and preserved evidence. Physiology withheld; required tubular labels and clinical calibration not established. |
| Synchronous manufactured playback | B4.3: SYNCHRONIZED_MANUFACTURED_PLAYBACK_VERIFIED, physiology admission WITHHELD. 201 samples, 0–4 s, exact 0.02 s clock. Residual 1.110e-15 mL/s, closed-volume error 1.906e-15 mL, sampled quadrature 5.278e-5 mL. End scrub 4.00 s / 201 of 201 in preview and production. Reset/play/pause and SHA-256/canonical receipt prepare/verify in preview. Coarse time grid rejected, no playable frames, play/export disabled in production. |
| Independent cardiopulmonary lab | Staged geometry build reported chamber closure and wall-contact accounting passed; coupled and feedback-off organ physiology solves reported audited mass balances, play/export enabled. This is independent research model evidence, not patient calibration. |
| Navigation and layout | Hub destinations resolve, lab/playback/hosted/anatomy navigation exercised; production hub live. Native controls reachable and reversible without losing case state on desktop. Four UI adapters active in inspector. |
| Release | Final staged source `4989a721523331f84603d833f4d191dd46289d13` and canonical production deployment observed. |

## Boundaries and future acceptance

- Real, de-identified CT cases on a suitable local workstation; live case bundle export/reimport; authenticated hosted service (reported OFFLINE in cloud browser); large-case performance, narrow devices, independent source GLB/WebGL rendering and XR on actual hardware were **not** independently accepted in this release. The cloud browser did not provide WebGL. These are explicit future user acceptance items, not silently passed tests.
- Synthetic geometry, sampled motion and manufactured numerical reference checks cannot establish clinical validity, anatomical accuracy for real patients, reliable physiology calibration, diagnostic suitability, or clinical outcome validity.
- Next: use this freeze for user acceptance, defect triage and research validation. No new computational or UI feature development unless explicitly reopened. Any defect/security patch should be independently scoped, recorded and regression-tested, without moving the original engine freeze.
