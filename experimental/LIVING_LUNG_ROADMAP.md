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

### Phase 3 implementation — LL.11–15 / UI.23
Functional physiology is integrated into the existing authorized coupled-breathing and cardiopulmonary result viewer. It consumes immutable R6 outputs; neither the case nor its solver result is altered. The standalone Phase 2.1 bilateral laboratory is separate and is not represented as a five-lobe cardiac pump.

- **LL.11 — airway function:** exact-frame signed lobar bulk flow, alveolar and pleural pressure, and effective airway resistance; fixed cycle-wide scales, synchronized regional waveforms and inspired/expired ventilation integrated using the solver's right-endpoint time grid. This is not branch-resolved velocity, wall shear or local lumen pressure. Legacy absence of a resistance field is explicit.
- **LL.12 — pulmonary haemodynamics:** exact-frame regional perfusion, effective downstream pressure and vascular resistance from a verified cardiopulmonary child on the identical respiratory time grid. No systemic bronchial circulation, pulsatile heart or inferred individual vessel flow.
- **LL.13 — V/Q distribution:** cycle-mean inspired and fresh ventilation, pulmonary flow, V/Q (source gas volume basis), relative ventilation/perfusion shares, and signed difference in shares. Finite zero, unbounded V with zero Q, and inactive V=Q=0 are distinct. These are lobar descriptors, not measured voxel perfusion or a shunt/dead-space fraction.
- **LL.14 — gas exchange:** cycle-mean alveolar O2/CO2 partial pressures, fresh dry STPD ventilation, uptake/release, mixed blood contents, equivalent arterial model values and oxygen delivery proxy. Full assumed parameters and published limitations retained. The model uses complete capillary equilibration, fixed dry fresh-gas flow, Hill O2 and linear CO2 content; no membrane diffusion limitation, dynamic gas concentrations or metabolic feedback. Source gas volumes are not silently treated as STPD.
- **LL.15 — synchronized mapping and checks:** piecewise-constant values on the five verified lobar surfaces, exact frame colors (geometry alone is interpolated), stable legends, per-lobe readouts, neutral source vs modeled comparison and a shared selection/timeline. Independent checks of regional flow sum, discrete volume balance, resistance-pressure law, pulmonary pressure head/flow, integrated ventilation/perfusion and content-based gas transfer/mixing; failed cardiopulmonary checks withhold those maps and explain the reason. No new case data transfer or duplication. Existing child publication and parent digest/CT/authorization checks remain authoritative. Numerical consistency is not clinical validation; finer bronchopulmonary mapping remains Phase 4.

Physiology reference: Powers & Dhamoon, *Physiology, Pulmonary Ventilation and Perfusion*, https://www.ncbi.nlm.nih.gov/books/NBK539907/ (conceptual reference, not calibration).

### Phase 4 implementation — LL.16–20 / UI.24
The **Multiscale** case workspace and independent **Acinar laboratory** provide separate, explicit scales of evidence. No new segmentation provider, atlas generation, worker or clinical navigation capability is asserted.

- **LL.16 — localization:** owner-authorized and digest-verified graph/source mask/CT identities, common native IJK and RAS coordinate frame, validated node coordinates, degrees, branch partitions and seam flags. Orbitable anonymous branch context, full selected chain, exact-ID search, native CT midpoint jump. User-reviewed same-lobe, non-seam, nonclosed airway chains may receive a local reference-label hypothesis with rationale and CT review attestation. These drafts are removable, exportable and case/graph/hash-bound, not persistent provider names, not propagated through the graph and not gold-standard annotation.
- **LL.17 — territories and correspondence:** exact published unrooted degree-one airway seed coordinates, assigned/unassigned/ambiguous voxel counts by lobe, individual estimated terminal mask occupancy where published, and independently checked same-lobe arterial/venous proximity records. No vascular connection is inferred. Reference bronchopulmonary segment labels and arterial associations are distinct from source graph identities; venous drainage is not one-to-one. No named segment mask or territory is fabricated.
- **LL.18 — peripheral structure:** separate source artery, vein and airway graphs, lobe filters, complete branch polyline inspection, non-seam endpoint counts, bounded context drawing, and explicit source gaps. EDT radius remains a voxel-distance proxy. Reference segmental and example right subsegmental a/b/c names do not enforce variants. This does not resolve terminal bronchioles or microscopic anatomy in CT.
- **LL.19 — acinar transfer:** two abstract parallel representative acinar groups. Each receives explicit dry STPD fresh-gas and blood flow shares, separate effective transfer-capacity shares and independent assumed relative membrane thicknesses. Steady oxygen supply/uptake and membrane transfer are coupled to a Hill blood-content law by monotone bisection. Carbon dioxide uses independent linear blood content and serial air/blood/membrane resistances. Degenerate V/Q and zero transfer are supported, and gas/blood/membrane balances plus perfusion-weighted content mixing are checked. Neither the schematic nor the parameters are observed histology or measured DLCO.
- **LL.20 — multiscale boundary:** on verified R6 cardio results, the functional physiology evidence panel opens a local acinar solve using exact published cycle-mean lobar dry STPD ventilation and pulmonary perfusion plus declared gas inputs. Parent and child hashes remain with the model report. Total V and Q are locked; only their assumed within-lobe shares, effective transfer and barrier factors can be changed. Default effective transfer scales by an explicitly assumed perfusion proportion of 5 L/min, not CT calibration. One-way fixed boundary; no feedback into R6. Standalone synthetic mode remains usable without a case. No patient-specific microscopic geometry, full acinar tree, capillary transit/PDE, Bohr/Haldane effects, individual vessel flow or clinical validation.

Conceptual scientific references (not calibration or validation): *Pulmonary vascular anatomy & anatomical variants*, https://pmc.ncbi.nlm.nih.gov/articles/PMC6039811/ ; *Lung Structure and the Intrinsic Challenges of Gas Exchange*, https://pmc.ncbi.nlm.nih.gov/articles/PMC5026132/ ; *Interactive, Visual Simulation of a Spatio-Temporal Model of Gas Exchange in the Human Alveolus*, https://pmc.ncbi.nlm.nih.gov/articles/PMC9580865/.

### Phase 5 implementation — LL.21–25 / UI.25
Research scenario tools use separate local output schemas; the source atlas and R6 publications remain immutable. The new laboratory is not a diagnosis, treatment response, physical instrument simulation or clinical release.

- **LL.21 — mechanism contracts:** five distinct lobar parameter sets for relative airway and pulmonary vascular resistance, available ventilated/perfused fractions, effective exchange area and barrier thickness. Each has explicit bounded model-domain parameters. Mechanism presets are hypotheses (e.g. resistance elevation, exchange-area loss); no disease labels are derived from imaging or inferred severity/dose. At fixed effective driving head the new compartment rates are baseline V or Q multiplied by available fraction divided by resistance multiplier. At fixed total V or Q these weights are independently normalized to the source totals; impossible all-removed conductance boundaries are rejected. This is a reduced-order algebraic experiment, not respiratory compliance, dynamic airway collapse or a new R6 pressure/volume/cardiac solve.
- **LL.22 — regional experiment:** synthetic five-lobe baseline available without authentication, or an exact published cycle-mean dry-STPD V and Q boundary from an authorized verified R6 child, with CT/parent/child identity. Recompute the neutral control and perturbation using the same acinar effective transfer equations. Assumed O2/CO2 capacity scales by baseline Q/5 and available exchange area, divided by barrier thickness. Compare regional V, Q, finite/unbounded/undefined V/Q, oxygen uptake, carbon dioxide release and content-based blood mixing; independent boundary and mass balance checks. No change to source results, no feedback, no disease calibration. Export is local and source authorization rechecked. Optional modeled scenario-minus-reference lobar color overlay on the original R6 surface; original motion and signal traces remain unchanged. The overlay is not a spatial measurement or a simulated disease-induced deformation.
- **LL.23 — source airway exploration:** explicit unrooted branch endpoint start, traversals only along exact shared endpoint published non-seam open chains; repeated-node or non-degree-two internal chains excluded. Selected complete centerline and endpoint, orbit/zoom, native CT jump, and nominal diameter vs minimum voxel-distance proxy (no clearance or safety inference). Separate unique explored, operator examined, proposed target, intentionally omitted and operator-marked inaccessible statuses. No actual sampling, mucosal inspection, optical lumen rendering, wall interaction, EBUS, collision/geometry-level fit or instrument directional route guidance. Coverage denominator is eligible source chains only. Local draft export contains exact source identities and rechecks authorization.
- **LL.24 — comparative experimentation and sensitivity:** neutral and regional scenario pairs, comparison bar charts and numerical audits, explicit six-factor bounded one-at-a-time sensitivity at each selected lobe (not probability distributions or confidence intervals). No treatment/dose decision support. Local results and parameter sets are reproducible through export.
- **LL.25 — technical benchmark and review contract:** manufactured reference, altered resistance, exchange and fixed-total checks, degeneracy/rejection, shared-endpoint graph tests and UI tests. Export records pending independent expert review and required evidence; no simulated expert sign-off. Independent annotated anatomy, pathology/physiology comparative benchmarks, validated instrument interaction, external cohort calibration and intended-use governance remain necessary.

Conceptual references (not calibration or validation): *Physiology, Airflow Resistance*, https://www.ncbi.nlm.nih.gov/sites/books/NBK554401/ ; *Physiology, Pulmonary Ventilation and Perfusion*, https://www.ncbi.nlm.nih.gov/books/NBK539907/ ; *Physiology, Lung Dead Space*, https://www.ncbi.nlm.nih.gov/sites/books/NBK482501/.

### Consolidation C.01–02 — UI.26
- **C.01 — workflow verification:** atlas registry rendering checks current case authorization again before reporting source evidence. Inventory fingerprints now cover optional territory, vascular, surface quality and display assets, including exact scoped asset IDs and duplicate entries. Refresh failure discards stale artifacts, jobs and active inspection; a new refresh can recover the same case. CT jump reports concurrent-operation blockage. Regression tests exercise transport, parent/result checks, source graphs, physiology, and the actual hosted shell with manufactured records, optional-evidence removal, outage/recovery, case switching and sign-out. No production patient data are used by these tests.
- **C.02 — fidelity inspection:** native graph rejects duplicate voxel nodes, non-neighbor edges and invalid branch closure. Fidelity review computes exact graph components, cycles, source length, isolated nodes, seams and bounded nearest disconnected same-lobe non-seam endpoint pairs (up to 50 within 5 mm; incomplete searches identified). CT jumps and research export are authorization-bound; no inferred edge or anatomical name. Published surface counts, mask identity, native mesh metadata, acquisition contact and mesh quality are reviewed against the current atlas; absence is explicit. Tissue material adds bounded two-pass normal diffusion on existing lobar triangles (maximum neighbor distance 3 mm, 20° angular bound, native-normal and scientific colors available). No vertex positions, triangles, masks, volumes, vascular geometry, solver fields or source publications are modified. Existing display refinement remains separate. True anatomical accuracy, source acquisition coverage, segmentation quality, independent expert annotations and physiological validation still require review; proximity does not establish a missed anatomical connection. C.03–05 remain separately scoped.

### Consolidation C.03–04 — UI.27
- **C.03 — physiological consistency and review:** basic published respiratory fields now reject malformed resistances, flow-sum, implicit right-endpoint gas-volume and pressure-flow discrepancies beyond R6 tolerances. Full coupled parameter contracts independently re-evaluate primary pressure effort, compliance, shared and lobar resistance, deformation feedback, regional/aggregate cycle summaries and pressure residuals, even without an alternate-grid publication. A discrete mechanical energy accounting reports opening-pressure and pleural drive work, shared/regional resistive loss, elastic storage change, implicit-step numerical loss and pressure-residual-bounded closure, in joules per cycle. The time-linked tracheal-minus-regional-pleural pressure versus modeled lobar gas volume path is not a measured clinical P–V loop. Child cardiopulmonary fields independently verify declared parameter bounds, volume-dependent vascular resistance, pressure and gas residuals, equivalent arterial oxygen pressure/saturation, oxygen-delivery proxy and content-mixing closure. Invalid child physiology is withheld, not silently calibrated. Legacy missing fields are explicitly unavailable. Tests include manufactured analytic data, mutations and an actual Python R6 mechanics/cardio solver output checked independently in JS.
- **C.04 — performance:** balanced (30 FPS target, maximum backing pixel dimension 1100), high (60 FPS / 1440) and economy (24 FPS / 720) profiles in the existing evidence dock. A monotonic elapsed-time scheduler skips display ticks without changing solver samples, end frame, physical period, or interpolated display-only map. Hidden tab pauses playback; camera interactions coalesce to one paint per animation frame. Cache fixed signal series/scales and field colors, preserve metric table DOM, reuse WebGL2 vertex array objects for native/soft normals and clean up on close. CPU submission durations and skipped/rendered tick counts are diagnostic, not measured GPU speed or guaranteed FPS; no triangle decimation, solver changes, or patient calibration. Backend compute/CT transfer are unchanged. Actual device and complex CT performance remain to be characterized. C.05 requires independent reference/clinical research validation; no clinical deployment claim.

### Consolidation C.05 — independent reference validation infrastructure / UI.28

- **Research protocol:** a dedicated local validation laboratory (`experimental/validation-laboratory.html`) supports four independent-reference comparison types. Before inputs are selected, the operator locks an explicit dataset/version or citation, non-identifying study code, method, relationship (held-out declared, calibration/input, unmatched/unknown, or manufactured), compatibility and approved de-identification review, and optional research tolerances. The SHA-256 protocol and exact original candidate and reference file SHA-256 digests are retained in a local report. This order and the hashes establish reproducibility, not a trusted preregistration timestamp, proof of independence, authenticity, expert sign-off or clinical acceptance. No default clinical cutoffs.
- **Anatomical validation:** compares all voxels of two same-grid integer-label NIfTI-1 masks (single-file unscaled 3D, explicit mm sform, identical shape and affine within 1e-5, maximum 64M voxels per mask). Candidate labels are PulmoSIMU 0 background and 1–5 LUL/LLL/RUL/RML/RLL; reference labels explicitly mapped. Optional expected candidate file hash binds the mask to the published source asset. Report full confusion matrix, per-lobe TP/FP/FN, Dice, Jaccard, physical volumes and signed difference, physical centroid distance. Both-empty is unavailable, incomplete lobe coverage explicit; no resampling, registration, anatomy inference, Hausdorff/surface distance or named branch validation. NIfTI qform is not the selected coordinate reference; sform must be explicit and operator reviewed.
- **Respiratory motion:** exports a read-only candidate snapshot from an authorized verified R6 coupled or cardiopulmonary result only after source, publication and current case authorization recheck. Includes exact final-cycle model frames, source RAS kinematic parameters, CT/respiration/lobar mask and available cardiopulmonary publication hashes; unavailable/invalid cardio fields not exported. A detached snapshot is not the original signed publication and cannot independently establish provenance or authorization. Compare at a protocol-locked exact model frame with reference paired RAS-mm landmarks, matching declared CT hash and same time; analytic source map, no fitted transformation or extrapolation outside source envelope. Report matched per-landmark model vs reference positions and error distances, RMSE/P95 and unwarped baseline. Spatial sparsity, manually matched respiratory phase and measurement uncertainty remain explicit.
- **Physiology:** whole-lung signed flow comparison to an original processed PhysioNet CPAP seven-column recording using a declared time origin, direction, maximum observed gap and minimum elapsed-time/sample coverage. Interpolate the exact model trace at eligible observed times only; no fitted clock, no extrapolation, no Venturi/pleural pressure comparison. Scalar comparisons lock quantity, region and unit before data selection (gas-volume excursion, inspired/expired volume, period, mean pulmonary perfusion, oxygen uptake, carbon dioxide release, equivalent arterial model oxygen pressure/saturation when available). Report signed/absolute residual and relative error only with nonzero reference. Modeled gas and measured gas-volume bases, acquisition condition and reference relationship require independent review.
- **Execution and review:** input hashing, gzip decompression with explicit byte budget and evaluation occur in a Web Worker; no upload, persistent storage, external request, case mutation, calibration or clinician sign-off. Reset cancels the worker and changes to either file invalidate the report. All four modes include clearly labeled manufactured software examples; they are not independent reference datasets. Detached candidate extraction checks exact frame flow/volume and endpoint consistency; gas extract does not contain all original solver fields, so no detached gas-law replay or original publication digest verification is asserted. Reports always retain pending independent expert review and clinical validation false.
- **Reference paths:** LOLA11 (https://lola11.grand-challenge.org/) official lobe segmentation benchmark; DIR-Lab (https://med.emory.edu/departments/radiation-oncology/research-laboratories/deformable-image-registration/index.html) independent landmark standards; Guy et al. PhysioNet CPAP v1.0.0 (https://doi.org/10.13026/25q9-y416) approved respiratory signal source. Reference files, terms, cohort selection and exact model/data compatibility must be established separately. No dataset from these sources was evaluated by this implementation.
- **Acceptance:** independently manufactured overlap, different reference label codes/byte order, anisotropic physical geometry, absent lobe, wrong grid/labels, altered endpoint/flow volume, mismatched CT/frame/units, known landmark and waveform residual, gaps, file/protocol digest and non-certification tests; actual Python R6 solver → JS extraction check; Chromium tests exercise four local worker modes, gzip, downloads, authorization withholding, input invalidation and compact layout. Scientific validation remains open until approved independent annotations, paired measurements, external cohorts, uncertainty and expert review are obtained. This completes the C.05 validation instrument, not clinical or external-cohort validation.

### Pulmonary Microcirculation PM.01–10 — UI.29 (Phases 1 and 2)

| Module | Implemented research capability |
|---|---|
| PM.01 | Native pulmonary artery and vein source context, separate from the generated model; atlas and mask provenance, exact same-lobe non-seam endpoint references, no inferred connections. |
| PM.02 | Generated arterial feeder and branching arterioles. |
| PM.03 | Cross-connected 4 × 4 capillary plexus. |
| PM.04 | Generated venules and venous drainage; topology and physical centreline lengths in µm. |
| PM.05 | Five representative lobar beds, orbit, vessel selection, anatomy colouring and bounded display geometry. |
| PM.06 | SI pressure-driven Poiseuille conductance and Kirchhoff conservation via a Dirichlet graph Laplacian. |
| PM.07 | Explicit effective viscosity, radius, bounded pressure-dependent distension and fractional recruitment; nonlinear convergence and no-forward-head handling. |
| PM.08 | Vessel-level effective resistance, pressure, signed flow, velocity, wall shear, recruitment, volume and residence proxy; exact respiratory-sample timeline with stable camera and source/neutral/scenario traces. |
| PM.09 | Read-only exact published R6 arterial head, effective downstream pressure, alveolar pressure and lobar flow; fixed continuous scaling at a positive baseline anchor. Standalone assumed example is separate. |
| PM.10 | Independent node-flow and power-balance checks, regional perturbations, worker computation, responsive inspection, authorized report export and regression checks. |

Standalone: `experimental/microcirculation-laboratory.html`. Case-linked: published R6 cardiopulmonary result → Functional physiology → Open pulmonary microcirculation. Multiscale anatomy also has a representative-model tab with separately inspectable verified vascular source networks. Native graph references never establish a microscopic connection. Reports distinguish all generated structure/assumptions from source artifacts.

The example is a representative 32-node, 46-edge bed, not a CT reconstruction of capillaries or a measured count of vessels. Parallel scaling is continuous and fixed across time and scenarios; one reference-flow match is construction, not independent validation. No parent model modification, pulsatile circulation, RBC rheology, true capillary sheet/air-blood membrane geometry, microvascular gas transfer or feedback. Conceptual reading: [The pulmonary vasculature](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192587/), [Modelling pulmonary blood flow](https://pmc.ncbi.nlm.nih.gov/articles/PMC2593627/), [Multi-scale lung modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3098667/). These do not validate the chosen parameter values or clinical use.

Verification: analytic tube and two parallel paths, topology disconnect rejection, fixed anchor and regional isolation, nonlinear pressure/recruitment response, no-forward-head and unanchored states, exact R6 manufactured fixture, actual Python R6 → JS contract, and browser acceptance for parameter changes, stable layout, mobile fit, worker, source review, export and authorization. Clinical/independent physiological validation remains pending.

### Microvascular consolidation PM.11–25 — UI.30 (subphases 2.1, 2.2, 2.3)

The prior PM.01–10 representative model remains available as a reference tab. The default consolidated model is accessible from the same standalone laboratory and verified R6 result or multiscale anatomy. Two mutually exclusive workspace views preserve the case boundary and do not infer new source topology.

| Subphase | Modules | Research implementation |
|---|---|---|
| 2.1 anatomical fidelity | PM.11–15 | Explicit deterministic per-lobe seed; asymmetric three-generation tapered feeder/drainer geometry; 8 × 8 jittered nonplanar lattice, 96 nodes and 183 curved vessels per lobe (compact 4 × 4 alternative, 32 nodes / 51 vessels); physical polyline lengths, radii, tortuosity and cycle rank; region/vessel/layer selection, separate verified native CT graph morphology with source hashes. |
| 2.2 physiological fidelity | PM.16–20 | In-vitro Secomb–Pries diameter/hematocrit-dependent apparent viscosity, or constant viscosity; bounded distension, smooth recruitment with first-order relaxation; backward-Euler lumped nodal RC storage with external pressure change and instantaneous tube resistance; optional explicitly assumed sinusoidal positive-head cardiac modulation, original R6 data unchanged. Sparse Dirichlet RC pressure solve (outlet-pressure gauge), independent KCL, inlet/outlet/storage mass, dissipative work and storage energy checks, exact source samples plus explicitly interpolated subdivisions. |
| 2.3 scientific credibility | PM.21–25 | Analytic tube and RC verification, actual Python R6 → advanced JS solver contract, geometry/source contracts, regional isolation, no-forward-head handling, deterministic one-at-a-time and 24-sample bounded parameter uncertainty at exact steady snapshots; distinct topology sensitivity (not mesh refinement); same-geometry time-step refinement; bounded one-parameter weighted flow-scaling calibration on training lobes and unchanged holdout lobes with explicit units, compatible conditions and separate dataset IDs, manufactured example and local JSON reference import with SHA-256, authorization-gated export. |

**Model choices and limits:** Not patient-specific capillary anatomy. CT arterial/venous context is verified but remains separate from generated micrometre geometry; topology and radius distribution are assumed and not lung morphometry measurements. Node compliance is effective storage computed from reference edge volumes and an assumed linear pressure law; geometric transport volume is distinct. RC solves pressure, not pulse wave propagation or inertance. Cardiac input is an assumed positive-head modulation, not measured cardiac/PA pressure. The parent R6 effective downstream pressure includes the parent gating model and is not local venous pressure. No-forward-head source states withhold local fields; reopening steadily initializes a new segment (reset reported, no storage continuity across invalid head). Initial state is steady, not periodic. Fractional recruitment is a constitutive conductance fraction, not open capillary count. The in-vitro apparent viscosity equation has a 3.3–1000 µm domain; constant discharge hematocrit, no red-cell phase separation/deformation, gas transfer, pulmonary in-vivo fit, pulse propagation or R6 feedback.

**Calibration boundary:** Neutral steady positive-head reference anchors establish fixed continuous scale per lobe; neither measured vessel count nor independent validation. The calibration review fits one common multiplicative flow factor to training lobes and reports separate holdout residuals; never modifies the simulation or published parent. Imported measurement identity/independence and physiological compatibility require human review. Only manufactured local examples evaluated here, no hospital data or independent-cohort validation. Snapshot intervals and percentiles are descriptive bounded-scenario results, not confidence intervals. Time-step comparison is numerical sensitivity, not clinical acceptance. Reference links: [Secomb & Pries 2013, eq 3–5](https://doi.org/10.1016/j.crhy.2013.04.002), [Burrowes et al. 2005](https://doi.org/10.1152/japplphysiol.01033.2004), [Numerical simulation of blood flow and pressure drop in pulmonary arterial and venous circulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4183203/). Scientific credibility follows principles of verification, validation and uncertainty quantification; independent external benchmarking and expert review remain outstanding.

**Safety and reproducibility:** Browser worker, local reference file ≤64 KiB, explicit de-identification/condition/split review, dataset-code-only schema, SHA digest, authorization on case-linked export and native source evidence, immutable source records. Reports contain generated geometry, edge field ordering, time samples, source boundary, parameters, storage/energy audit, and optional sensitivity, refinement and calibration review. No patient identification fields, model publishing, automatic clinical recommendations or clinical validation claimed. Frame-vessel budget bounds computation and export size. Baseline tab remains independently reproducible.

### Pulmonary Microcirculation Phase 3 — PM.26–35 / UI.31: transient alveolar–capillary gas exchange

This is the Phase 3 **microvascular consolidation extension**, not a renumbering of the original Living Lung phases LL.01–25. The original LL roadmap, acinar laboratory, pathophysiology laboratory, validation infrastructure and verified R6 publication remain intact. Resume the prior higher-level roadmap after assessing this extension.

| Module | Implemented capability |
|---|---|
| PM.26 | Explicit dry-STPD ventilation boundary, exact R6 source identity and fresh ventilation integral. Positive source lobar bulk flow × reviewed fresh fraction × declared STPD conversion; held right-endpoint rate on each original interval, preserving its integral. The standalone assumed four-L/min example is separate. |
| PM.27 | Transient two-species advection along actual signed RC edge flows. Pressure ordering solves implicit upwind nodal mass transport; RC storage volumes scaled by the same fixed neutral flow anchor, boundary ports have no storage. |
| PM.28 | Effective fixed-volume lobar dry air reservoir; implicit fresh-gas replacement and conservative signed local air/blood membrane exchange. Assume total O2 and CO2 conductances, allocate via scaled reference capillary surface and alter with solved radius/recruitment and local thickness. |
| PM.29 | Equilibrium Hill O2 content including dissolved oxygen and independently linear CO2 content; nonlinear inverse pressure. Transport of content, not averaged partial pressures. |
| PM.30 | Flow-weighted pulmonary venous mixing, outlet PO2/PCO2/saturation, regional and whole membrane exchange rates, valid coverage and explicit separate geometric residence-time proxy. |
| PM.31 | No-forward/reverse boundary and unanchored states withhold local gas fields and reset segment; initial blood mixed venous and explicit assumed alveolar composition. No invented inflow or whole-lung mixing across unavailable lobes. |
| PM.32 | Orbitable actual generated graph colored by computed nodal PO2, PCO2, saturation, signed O2 transfer or CO2 release. Color interpolation along rendered edges is illustrative; quantitative node inspector, regional table, separate O2/CO2 waveforms, stable responsive playback, no competing panel. |
| PM.33 | Regional membrane thickness, fresh ventilation and conductance perturbations; global chemistry and dry reservoir assumptions; non-target beds unchanged. Zero-conductance and zero-fresh-air controls. |
| PM.34 | Independent per-step species mass closure across air, blood, ventilation and boundary transport, RC volume closure, original sample alignment; optional combined RC/transport time-step refinement of same topology/source with exact-source-sample PO2 RMSE and coverage. |
| PM.35 | Dedicated Gas exchange tab in standalone and R6-linked microvascular laboratory using the latest solved consolidated bed, worker computation, stale-result invalidation, authorization-gated export with exact source IDs, numerical and browser acceptance. |

**Equation choices:** For a node with effective old/new blood volume in dL, advected content is `(old species mass + dt * incoming species flux)/(new volume + dt * outgoing blood flux)`. Directed edges follow the signed pressure gradient; each transport step uses current right-endpoint RC flows. Fresh replacement of a constant dry-STPD air reservoir is implicit; membrane transfer uses an implicit local two-reservoir solve for the signed species flux with equal and opposite air/blood updates. Node exchange uses capillary edge half-area allocation; alternate node sweep direction, first-order operator splitting. Outlet species content is the advected boundary sample before the local membrane update; time refinement captures splitting sensitivity. O2 and CO2 closure is discrete species conservation, not proof of total dry gas/inert-gas or full acid-base balance. The effective lobar air reservoirs use an assumed reference volume split, not dynamically registered alveolar geometry or source CT volume. Whole mean exchange is withheld when any interval cannot be transported. Initial reservoirs are assumed (not periodic); no direct clinical interpretation.

**Scientific limitations:** No explicit RBC transit trajectories, individual observed alveoli, gas-dependent perfusion feedback, dynamic air-volume/pressure balance, inert gas, Bohr/Haldane/pH/bicarbonate coupling, extracapillary shunt, tissue metabolism, measured transfer capacity or independent physiological validation. Assumed parallel scaling does not establish real capillary counts or lung area. Geometric residence proxy is separate from RC blood storage and is not a measured transit-time distribution. Gas pressure field is nodal in a generated graph, never a measured CT-derived field. Source parameters remain immutable; displayed gas-chemistry choices are research overrides. No automatic clinical recommendations.

**Verification:** independently calculated single-compartment RC upwind update, signed two-reservoir membrane implicit relation, Hill inverse, zero conductance, isolated regional perturbations, no ventilation with transient residual gas, exact parent fresh-gas integral and mismatched identity rejection, actual Python R6 → advanced RC → transient gas species closure, unavailable source-frames withholding, same-model time refinement, and browser checks for field changes, playback stability, mobile dimensions, stale result and source authorization. Conceptual references: [Lung structure and the intrinsic challenges of gas exchange](https://pmc.ncbi.nlm.nih.gov/articles/PMC5026132/), [Pulmonary gas exchange and acid-base balance during exercise](https://pmc.ncbi.nlm.nih.gov/articles/PMC8315793/), [Zurita & Hurtado 2022 computational capillary perfusion and gas exchange](https://doi.org/10.1016/j.cma.2022.115418) (not validation of this reduced-order model).

## DT.01–02 · generated septal interface and reciprocal closed-loop physiology (UI.32)

Research release, independent of published R6, PM and case geometry. Entry:
`experimental/digital-twin-laboratory.html`. The workstation's Multiscale
anatomy → Digital twin evidence panel reads verified source candidate lobe
counts and source hashes; it never invents a bridge to unobserved capillaries,
passes patient data to the laboratory, or modifies published experiments.

- DT.01: each quadrilateral of the existing generated capillary lattice has
  two closed, consistently oriented polyhedral chamber proxies. Actual PM edge
  length/radius determines cylindrical wall area. Allocate an assumed contact
  fraction only to adjacent chambers; sum allocated wall contact exactly,
  exclude unassigned feeder/drainer links, and check per-chamber area limits.
  Local assumed barrier thickness gives an area/thickness index. Use
  continuous parallel scaling from an assumed 70 mL reference capillary blood
  volume and a steady hydraulic reference; never interpret scaling as a counted
  alveolus or patient measurement. Provide five assumption perturbations.
- DT.02: integrate RV, PA, PV, LV, SA, SV and five lobar capillary blood
  compartments plus five variable dry gas reservoirs in common time. Signed
  upstream species advection conserves blood volume. O₂/CO₂ transfer is
  equal/opposite between air and blood, and ventilation tracks inert N₂.
  Report external-air and metabolic source/sink-adjusted global mass residual.
  Explicit volume and advection, locally linearly implicit gas exchange,
  bounded positive pressure/content inversion; rejected invalid states are not
  silently corrected. Reduced-order elastance heart and pleural/airway
  mechanics include bidirectional thoracic blood-volume/external-pressure
  feedback, pressure recruitment, delayed alveolar-hypoxia vascular response,
  arterial-gas/pH respiratory drive and assumed Hill/Bohr/Haldane buffering.
  Compare same initial species masses and volumes with joint feedback ablation;
  provide a half-step numerical sensitivity report and final-breath drift.
  Playback displays the final two simulated breaths without forced periodicity.
- Limitations: no native alveolar segmentation, microvascular image-derived
  geometry, independent collision/packing analysis, true septal membrane surface
  mesh, regional CT-registration/deformation, resolved flow CFD, measured DLCO,
  dead-space/shunt and bicarbonate chemistry calibration, neural/renal
  regulation, heart anatomy, patient-specific pressure–volume calibration,
  longitudinal updates, independent clinical validation or treatment use.
  The animated organ schematic shows reservoir states, not native motion;
  pressure and saturation are model outputs, not clinical predictions. The
  joint ablation is not an isolated causal effect and time-step sensitivity is
  not validation. Shared closed-loop state is a new research baseline; PM
  vascular graph dynamics and R6 patient-specific candidate anatomy remain
  separate. Next stages: DT.03 calibration/identifiability and uncertainty,
  DT.04 versioned longitudinal updated state, DT.05 external clinical validation.

## DT.03 · calibration, identifiability and conditional uncertainty (UI.33)

Entry: `experimental/digital-twin-calibration.html`, linked from the
workstation, native evidence panel and DT.01–02 laboratory. This independent
research-only client-side laboratory fits a small subset of DT.02 effective
parameters, not observed anatomy or patient measurements.

**Observation contract:** exact schema `pulmo.dt.calibration-observations/1`,
self-declared synthetic/assumed research origin, complete fixed conditions and
fixed generated-geometry configuration, unique known output names, exact units,
value and positive error scale, and explicit fit/holdout/exclude role. Excluded
observations are null and not imputed. Unknown fields/units/clinical record
metadata are refused; real patient measurements are explicitly prohibited.
Local import/export only (32 KiB packet cap); no API, network transfer or
persistent patient storage. The fixed known context includes breath/heart timing,
inspired fraction, Hb, assumed effort/metabolism/RQ, target lobe, warm-up and
feedback gains. Those assumptions are not estimated from CT. Observations are
**simulated final-breath summaries**, not interchangeable with momentary ABG,
FEV1, pulse oximetry, DLCO, right-heart catheterization or other clinical
observations without a validated measurement operator and matched context.
Synthetic scenarios supply exact known truth or fixed small measurement
offsets. The fitting engine receives the packet only, never its hidden truth.

**Inverse method:** fit global airway resistance multiplier [1,5], target-lobe
vascular resistance multiplier [1,5], and effective generated barrier proxy
[0.35,2.5] µm in bounded normalized log coordinates. Use weighted SSE with
explicit scales, forward finite difference sensitivity, locally damped
Gauss–Newton, clipped trust steps, accepted improving iterations, bounded
evaluation budget; reject invalid forward solutions and retain failures.
Withheld outputs do not enter the optimizer. Under three observations or
rank-deficient sensitivity, withhold parameter estimates; report initial or
diagnostic anchor rather than fabricated values. Report singular values,
numerical rank, condition number, a separately labeled heuristic practical rank
(singular value >=2 in scaled log coordinates), boundary and poor-fit flags.
Neither full local rank nor small error proves global identifiability.

**Uncertainty:** conditional local linear covariance from weighted Jacobian
Gram eigenpairs, projected one-sigma parameter ranges, six bounded directional
forward perturbations, output scenario envelope, half-step integration at the
candidate and alternate lattice (without refitting). Withhold covariance/ranges
for rank-deficient or boundary-limited estimates. Directional envelope is not a
confidence region; scales are assumed independent errors, not empirically
estimated measurement covariance. Show fit and withheld residuals, initial vs
candidate, synthetic truth when generated locally, final-breath drift,
numerical conservation, rejection count and optimizer history.

**Evidence:** immutable serialized packet/result with canonical SHA-256
fingerprints (content identity, not authentication). No mutation of R6, source
CT or published assets. Browser worker operations report progress and can be
cancelled; stale outputs are invalidated on assumption changes. Local experiment
does not transfer patient data. Default uses four assumed warm-up breaths for
bounded runtime and reports residual drift; no periodic initialization or
claim that clinical observations have the same sampling operator. Synthetic
holdout is a software check, not independent validation. FDA conceptual
credibility guidance (https://www.fda.gov/media/154985/download) distinguishes
calibration from independent validation. No regulatory compliance claim.

**Remaining gates:** validated measurement operators and authorized deidentified
data, independently measured boundary conditions, multiple-start/profile
likelihood or global identifiability where appropriate, measurement covariance,
model discrepancy and broader sensitivity, independent cohort evaluation.
DT.04 will need immutable temporal observations, state update/re-estimation with
uncertainty and history, rather than overwriting old calibrations; DT.05 must
be independent clinical validation with pulmonology collaborators.

## DT.04 · longitudinal research state and observation assimilation (UI.34)

A separate local research laboratory projects the DT.03 three-parameter
calibration into ordered synthetic observation episodes (relative integer
days, maximum 20 visits / 3650 days). Baseline must be an interior, locally
and practically informative, locally stopped fit. The temporal state is an
effective normalized log parameter vector, not the instantaneous organ
state. Random-walk prediction preserves the mean and increases covariance by
diagonal assumed process variances per elapsed day. Each visit uses the
actual DT.02 forward operator, explicit observation roles and independent
assumed error scales. A whitened normalized innovation RMS using the prior
predictive covariance screens incompatible observations. Accepted visits
perform bounded, prior-penalized local Gauss–Newton re-estimation, using a
local posterior information matrix for conditional covariance. Nonconvergent
or incompatible updates retain the predicted prior rather than forcing a fit.
Local measurement rank is reported independently of the prior; missing or
held-out observations never enter the update. Geometry, target lobe and
warm-up must stay fixed; explicitly supplied episode conditions may differ.

Five generated synthetic visits test initialization, compatible full update,
sparse measurement information, conflicting innovation and subsequent
recovery. The synthetic generating parameters are available only for
comparison in the UI and are not passed to the assimilation engine. Selected
episodes expose forecast vs posterior outputs, fit/holdout/excluded rows,
parameter trajectories and conditional one-sigma ranges, covariance and
content fingerprints. Each entry has a parent SHA-256, observation hash,
fixed process hash and content hash; the baseline also records its source
DT.03 calibration hash. Duplicate or nonchronological packets and structural
changes are refused. Export the version journal and replay input separately;
replay rebuilds versions from observation packets and process assumptions,
never trusting imported estimates. Worker progress and cancellation preserve
the last completed journal. No data uploads, backend persistence or real
patient fields. Hashes establish content integrity, not authenticity.

Limitations: effective episode parameters do not model continuous
inter-visit biology, growth, pharmacology or disease progression. The process
covariance and innovation threshold are research assumptions, not estimated
clinical noise or a validated statistical decision rule. Gaussian local
uncertainty is approximate near bounds (parameter ranges are clipped and
marked); propagated output ranges are conditional linear approximations,
not confidence intervals or population coverage. Model error, correlated
measurements, independently validated measurement operators and true
longitudinal cohort evidence remain outstanding. Independent validation
(DT.05) requires an approved study, independent authorized data, clinically
meaningful endpoints and collaborators; software checks cannot establish
a clinically validated or patient-specific digital twin.

## DT.05 · independent-validation preparation and prospective research evaluation (UI.35)

A separate browser-only protocol and evaluation laboratory implements the
workflow needed before any clinical validation study: choose the context of
use and fixed synthetic chronological split, declare endpoint-specific
absolute error tolerance, maximum RMSE and absolute bias, and minimum
within-tolerance fraction before locking the protocol. Three synthetic
trajectories have day-0 training/calibration and separately withheld day-14
and day-42 comparators. Freeze predictions from DT.03/DT.04 baseline states
and assumed future boundary conditions (no follow-up measurements or
assimilation); only then generate or import the comparator. All six scheduled
pairs and three trajectories per endpoint are required; invalid forecasts and
missing comparator values remain in the denominator. This is temporal
holdout within synthetic trajectories, not a subject-independent clinical
cohort split. Assumed comparator import is strict, schema/units/order/hash
bound and research-only; no clinical data should enter this browser tool.

Five paired endpoints (tidal excursion, pulmonary arterial pressure, arterial
O2 and CO2 pressures, cardiac output) report descriptive MAE, case-balanced
MAE, RMSE, signed bias, complete paired coverage, fraction within tolerance,
conditional combined-one-SD fraction (assumed independent uncertainties),
and a day-0 persistence forecast benchmark. Repeated visits are not IID;
no CI, statistical significance or clinical acceptance is inferred. All
criteria must pass; insufficient coverage takes precedence. Separate
alternate-grid and half-time-step effects quantify sensitivity at the
synthetic comparator parameters, including the observed pulmonary arterial
pressure and cardiac output discrepancies. Thresholds are deliberately not
relaxed to conceal these differences. The matched comparator shares the
same equations with alternate numerical discretization; drift and missingness
scenarios exercise failure handling. None is independent clinical validation.

Protocol, baseline sources, frozen predictions, comparator and evaluation
are content-addressed; export complete evidence bundle. Hashes are content
identity, not authenticity, external time-stamping or independent
preregistration. Worker progress and cancellation preserve locked evidence.
No persistence or uploads; export before leaving. The clinical readiness
panel distinguishes uncompleted context-of-use mapping, independently
predeclared study, authorized external measurements and specialist/statistical
review. FDA credibility guidance (https://www.fda.gov/media/154985/download)
distinguishes calibration from independent validation. No regulatory claim.
Actual clinical validation remains blocked until external data, authorization,
measurement operators, acceptance criteria, clinical expertise and independent
analysis are available. Numerical sensitivity revealed by the matched fixture
is an engineering research priority, not clinically validated physiology.

## DT.05.1–04 · fixed physical closure, numerical verification and structural uncertainty

**Root cause reproduced:** PM's 4 × 4 and 8 × 8 lattices are distinct generated
networks (different feeder generation, radii, paths, width and contacts), not
spatial discretizations of one organ. At the same assumed capillary blood
volume, the three frozen DT.05 seeds yielded raw conductance ratios
1.48246, 1.53598 and 1.43805. The former DT.05 comparator combined a changed
physical topology with a finer time step. Calling that difference numerical
mesh error is unjustified.

**DT.05.1:** retain the existing default 8 × 8 generated bed as an explicit
physical closure for the reduced-order closed-loop model, including its
hydraulic and membrane coefficients. Both illustrative lattice options retain
their own raw geometry and accounting; neither changes the physical bed.
The anatomical model result records both bases. This is a declared modelling
choice, not a proof that the 8 × 8 bed is the true pulmonary microcirculation.
Raw 4 × 4 coefficients remain available only as an explicit structural stress
scenario, not as the primary forward-calibration operator. PM.01–35 and R6
source publications are unchanged. Version identifiers and the DT.03 observation
packet schema are advanced; older synthetic packets, replay journals and
validation protocols must not be silently relabelled as corrected results.

**DT.05.2:** on the same physical generated bed, freeze the steady reference
edge resistances and solve a linear Dirichlet network after subdivision into
1, 2 and 4 equal series resistances per original edge. This checks hydraulic
conductance and nodal/boundary flow conservation without changing the assumed
physical topology. It does not establish nonlinear spatial convergence of a
pressure-dependent vessel law or mesh-resolved pulmonary haemodynamics.
For coupled physiology, independently evaluate 8, 4 and 2 ms time steps;
separate display-grid invariance from raw alternate topology sensitivity.
The reduced-order model remains a lumped organ circuit.

**DT.05.3:** reissue the prospective research protocol under a new model version
with the same trajectory design, five endpoints, tolerance, RMSE, bias,
coverage, and within-tolerance thresholds. The main matched comparator is
now the *same* physical bed at a finer step; retain the raw alternate topology
comparison as an independent structural stress criterion using the identical
rules. The former failed evaluation has not been overwritten: baseline
and corrected summaries are saved in DT05_CORRECTIVE_EVIDENCE.json and the
original model remains in commit 16d984b. Five of five fixed-bed synthetic
criteria pass, whereas the raw structural alternative still fails PA pressure
and cardiac output criteria. The fixed-bed pass cannot be presented as a
pass across structural uncertainty or independent clinical validation.

**DT.05.4:** residual limitations, explicitly carried forward: real pulmonary
microvascular topology, empirical geometric/haemodynamic closure, structural
model discrepancy, pressure-dependent nonlinear network convergence, independent
measurement operators and covariance, broader identifiability and uncertainty,
longitudinal data and independent clinical validation. No tolerance relaxation,
patient calibration, clinical claims, or authorized case mutation. Assess
structural sensitivity before using any proposed clinical model.
