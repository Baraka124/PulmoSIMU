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
