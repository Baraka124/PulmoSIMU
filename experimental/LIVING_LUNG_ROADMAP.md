# PulmoSIMU — Living Lung Environment
## Scientific architecture and development acceptance (LL.01–LL.25)
This roadmap is research-only. The target is a physiologically driven, multiscale pulmonary environment, not a cosmetic animation, clinical navigation platform, or validated procedure simulator.

### Permanent scientific contract
- Anatomy has separate identifiers for tissue segments, bronchial branches, arteries and venous drainage; do not identify one from another without evidence. Reference configurations and variants are not case findings.
- Evidence classifications: **reconstructed candidate** (verified published mask lineage and positive per-layer evidence), **reference only** (literature anatomy, not individually localized), **modeled estimate** (explicit model publication), and **unresolved** (missing, invalid or insufficient evidence). No clinical validation is implied.
- Native geometry remains immutable. Display refinement and lighting must not create additional measured structures. Geometry-derived territory estimates are not named bronchopulmonary segments, perfusion, or ventilation.
- Link every available empirical structure to case ID, CT identity, artifact digest and review state. Derived fields, models and limits must retain their lineage. Never bridge disconnected networks or generate unseen vessels or bronchi as patient-specific geometry.
- Separate conducting airways, parenchymal segments, pulmonary arteries/veins, systemic bronchial circulation, lymphatics, innervation, acinar/epithelial structures, pleura, thoracic cage, diaphragm and heart.
- Preserve owner-only access, byte-level integrity, bounded resources, responsive task-based workflows, reproducibility, numerical balance and uncertainty. Use manufactured research fixtures before authorized case review.

### Phase 1 — anatomy foundation (LL.01–LL.05)
LL.01 reference hierarchy, including five lobes, 18 conventional segment labels (right 10, left 8 in a common configuration), combined/split left variants, separate bronchial tree, anonymous subsegmental categories, vascular topology, microarchitecture and thoracic context. Reference anatomy must never be treated as observed anatomy.
LL.02 case-bound source-mask and surface audit with exact atlas/source identities, classification, source volume, triangle counts and reported graph counts. Coverage denominator is eight supported atlas layers, not a percentage of the entire lung. Terminal assignments are separate modeled estimates.
LL.03 searchable hierarchy, evidence filters, expansion/selection, reference sources and native geometry isolation only where supported.
LL.04 static anatomical inspection scenes, independently fitted camera, translucent context, scientifically separate surface representations and restrained illustrative materials. Preserve clipping, CT coordinate picking and source geometry.
LL.05 thoracic context and CT review access; catalogue diaphragm, ribs, pleura, heart and other unsupported structures explicitly as references, not generated patient-specific geometry. Actual segmentation of additional thoracic structures requires verified provider outputs and subsequent expert review; phase 1 does not assert these are reconstructed. No changes to R6 solver or existing case artifacts.

### Phase 2 — respiratory mechanics (LL.06–LL.10)
LL.06 anatomical boundary conditions; LL.07 diaphragm and chest-wall motion using observed data when available, otherwise labeled model assumptions; LL.08 regional parenchymal deformation and interfaces; LL.09 airway and vascular structural response; LL.10 coupled cardiac/respiratory phase and stable playback. Validate displacement, constraints, numerical conservation and evidence limits.

### Phase 3 — functional physiology (LL.11–LL.15)
LL.11 airway flow and pressure; LL.12 pulmonary vascular haemodynamics; LL.13 ventilation, perfusion and V/Q mapping; LL.14 gas exchange and explicit physiological model inputs; LL.15 synchronized computed fields and quantitative comparisons. Separate systemic bronchial circulation from pulmonary circulation; never visualize inferred flow as a measured field.

### Phase 4 — multiscale (LL.16–LL.20)
LL.16 named branch localization against imaging with uncertainty; LL.17 segmental territory and arterial/venous correspondence; LL.18 subsegmental and peripheral airway representation; LL.19 acinus, capillaries and gas barrier reference/model structures; LL.20 multiscale coupling and independent limits of resolution. Never promote microscopic models to CT-derived anatomy.

### Phase 5 — pathophysiology and virtual experimentation (LL.21–LL.25)
LL.21 disease-model contracts; LL.22 regional/comparative scenarios; LL.23 research bronchoscopy and instrument interaction bounded by available geometric evidence; LL.24 model sensitivity, uncertainties and intervention scenario comparison; LL.25 expert-led benchmarking and scientific validation. No clinical deployment claim without separate validation and governance.

### References for the reference taxonomy
- Kandathil & Chamarthy, *Pulmonary vascular anatomy & anatomical variants*, 2018: https://pmc.ncbi.nlm.nih.gov/articles/PMC6039811/
- Fine anatomical classification of the bronchi in left lower lobe, 2025: https://pmc.ncbi.nlm.nih.gov/articles/PMC12263126/
- Anatomy, Thorax, Lungs: https://www.ncbi.nlm.nih.gov/books/NBK470197/
- Anatomy, Thorax, Bronchial: https://www.ncbi.nlm.nih.gov/books/NBK537353/
- Anatomy, Thorax, Pleurae: https://www.ncbi.nlm.nih.gov/books/NBK541079/
- Gas and Aerosol Mixing in the Acinus: https://pmc.ncbi.nlm.nih.gov/articles/PMC3386788/

### Phase 2 implementation — LL.06–10 / UI.21
A read-only living mechanics instrument for *verified* coupled R6 publications (including verified cardiopulmonary children). Existing cases, numerical solver and primary outputs remain unchanged; no new run is necessary for compatible publications.

- LL.06: recompute frame-wise directional excursion and continuous-map Jacobian bounds from the source coordinate system; a fixed source-acquisition envelope can be compared with its modeled deformation. The envelope is not a chest-wall/pleural collision model.
- LL.07: show signed inferior motion and right–left/anterior–posterior excursion bounds with common timing. The guide uses the published acquisition extents and superior/inferior knots. No diaphragm or rib mesh is manufactured; observed motion would require registered respiratory imaging and source-derived thoracic structures.
- LL.08: shader evaluates displacement magnitude (mm) and local Jacobian volume change (relative to the source state) from the same analytic map. Display interpolation only; fixed cycle-wide scales, identical camera source/model split comparison and synchronized lobar mapped-volume/contact-area traces. Native contact audit is not actual fissural sliding. The reported gas volume remains distinct from mapped tissue/mask volume.
- LL.09: synchronized length change, geometric effective transverse area change and RMS displacement for available published source-network samples, with lobe filtering and explicit unavailable state. This is not a lumen cross-sectional measurement, vascular compliance, airflow or haemodynamic calculation. No named branch is invented.
- LL.10: unified playback clock, frame-accurate seek to min/max model gas volume, guard looping with the existing flow/volume tolerances AND conservative endpoint-map difference ≤0.10 mm (technical display criterion, not clinical). Exact frame reports remain immutable. Optional assumed cardiac timing reference advances on the same elapsed playback clock; it is not an ECG, heart contraction, pulsatile flow or coupled cardiac feedback. For a cardiopulmonary child, published respiration-modulated perfusion remains unchanged and is plotted separately. Mechanically coupled cardiac/chest-wall motion needs an independently specified and validated model or registered imaging.
- Verification: analytic-field fixtures, endpoint seam, fixed-scale, source-network missing-data, exact playback/clock and mock WebGL scene separation; actual rendered UI regression is separately maintained. No diagnostic or clinical validation claim.

### Independent Phase 2.1 — coupled thoracic mechanics laboratory / UI.22
Implemented as a separate deterministic assumed-research experiment at `experimental/thoracic-mechanics.html`. Existing case publications and R6 solver remain immutable. No case data are requested, transmitted or associated with this experiment.

- **2.1A — diaphragm and wall force balance:** two bilateral gas compartments with independent diaphragm and wall displacement coordinates. Explicit respiratory muscle drive, stiffness, damping, effective pressure-work areas and central/per-side airway resistance. Overdamped equations `B dx/dt = Fmus + A Ppl - K x + Freaction`; projected unilateral lower/upper travel stops. Positive diaphragm coordinate is inferior excursion; positive wall coordinate outward.
- **2.1B — pleural packing and contact:** effective cavity change `Ad*d + Aw*w`; packing mismatch = gas volume change + half the feedback-scaled intrathoracic blood volume change − cavity change. Relative pleural pressure is packing elastance × mismatch plus contact elastance × max(0, mismatch − clearance). Hard stops enforce coordinate travel constraints; the unilateral compliant packing term permits effective compression. Neither is a segmented chest-wall collision test, fissural sliding, physical pleural gap measurement or finite-element contact solver.
- **2.1C — reciprocal heart–lung coupling:** closed-loop RV → PA → PV → LV → SA → SV → RV fluid circuit, ideal directional valves at ventricular ports, positive hydraulic resistances and time-varying ventricular elastance. Thoracic chambers share a feedback-scaled mean bilateral relative pleural pressure converted to mmHg; changes in total RV/PA/PV/LV blood volume feed back into thoracic packing. This is actual bidirectional reduced-order numerical coupling, not a phase clock or a generic ECG animation. No gas exchange or clinical calibration. Zero-coupling control removes both feedback directions; all other model parameters and initial state identical.
- **2.1D — reproducibility:** four warm-up breaths and two displayed breaths; no automatic looping or assumption of periodicity. Fine step ≤1 ms, coarse step ≤2 ms; both models checked on both grids for positive states, discrete gas/blood conservation, airway pressure balance, nonnegative valve flows and contact pressure, hard-stop bounds and reaction force balance. Numerical refinement tolerances explicitly recorded. Report export includes primary/control parameters, frames, audits and limitations. Presets: symmetric effort, reduced right drive, restricted travel and coupling disabled.
- **2.1E — visualization:** solved displacements and cardiac compartment volume drive a clearly labeled abstract frontal thoracic schematic with fixed reference contours, pressure/flow and constraint charts, exact-frame timeline, and primary/control comparison. Responsive independent lab, not a source CT or segmented anatomy. Future actual thoracic contact/deformation will require complete source-derived pleural, rib, diaphragm and heart geometry, registered respiratory/cardiac imaging, constitutive parameters, geometry-level contact and independent validation. No such geometry is fabricated.

Conceptual references (not calibration or validation of this implementation):
- Marconi and De Lazzari, *A lumped parameter model of airway/lung mechanics* (2018), https://doi.org/10.46354/i3m.2018.emss.008
- *Closed-loop real-time simulation model of hemodynamics and oxygen transport in the cardiovascular system*, https://pmc.ncbi.nlm.nih.gov/articles/PMC3751725/
- *Model based care in the ICU: A review of potential combined cardio-pulmonary models*, https://pmc.ncbi.nlm.nih.gov/articles/PMC11500922/
