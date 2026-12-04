# R3 — Integrated computational interventional pulmonology
## R3-01: semantic reference contract
This release is a research specification, not a patient model or clinical device. It leaves the RC3A reference procedure intact. The independently versioned contract contains a single explicit 18-territory branching variant (right B1–B10; left B1+2, B3–B6, B7+8, B9–B10), 31 semantic nodes, five lobes, nine named nodal stations and three synthetic case specifications. Named nodal stations are not spatial segmentations. No tissue composition, numerical material parameters or geometry are assigned. The carina-origin synthetic RAS-mm coordinate convention is separate from all CT and XR world coordinates. No registration or transforms are implied. The operator case projection omits target anchors and research-truth fields; the public engineering contract is not a secure hidden-answer mechanism. Case launching is disabled.

### Evidence and verification
- Bronchial nomenclature and variants: https://litfl.com/bronchoscopic-anatomy/ and https://www.ncbi.nlm.nih.gov/sites/books/NBK553123/
- Quantitative lung structure: Hsia et al., ATS/ERS statement, 2010, DOI 10.1164/rccm.200809-1522ST. https://pubmed.ncbi.nlm.nih.gov/20130146/
- Volume-filling generation: Tawhai et al., 2004, DOI 10.1152/japplphysiol.00520.2004. https://pubmed.ncbi.nlm.nih.gov/15322064/
- Nodal vocabulary and anatomical boundary requirements: https://pmc.ncbi.nlm.nih.gov/articles/PMC4499584/
- Before geometry activation, document source, population, respiratory phase, units, parameter ranges, uncertainty, license and version. Validate lengths, lumen diameters, angles, branch connectivity, territory coverage, watertightness, cross-structure intersection, scale and laterality. Never infer clinically safe trajectories from semantic connectivity.

### Roadmap (all later phases planned; no clinical validation)
| Phase | Deliverable |
|---|---|
| R3-01 | Semantic specification and reproducibility contract; dimensional parameter evidence remains pending |
| R3-02 | Central airway geometry, lobes, fissures, pleura, territories |
| R3-03 | Peripheral airways and pulmonary arterial/venous generation |
| R3-04 | Mediastinal nodes, upper airway and thorax |
| R3-05 | Lesions, material parameters, respiratory deformation |
| R3-06 | Conventional and convex EBUS instrument geometry |
| R3-07 | Shaft, articulation, camera and working channel |
| R3-08 | Forceps, aspiration, brushes, sheaths, radial probes |
| R3-09 | Physical trolley, grasping and exchange |
| R3-10 | Mechanics, contact and haptics |
| R3-11 | Endoscopic optics and mucosa |
| R3-12 | Tissue-linked convex ultrasound |
| R3-13 | Radial ultrasound and peripheral localization |
| R3-14 | Synthetic CT and planning |
| R3-15 | Target verification and respiratory compensation |
| R3-16 | Jaw mechanics and tissue deformation |
| R3-17 | Virtual biopsy and aspiration; quality from interaction |
| R3-18 | Persistent captured material and extraction |
| R3-19 | Physical containers, lids, slides, racks and transfer |
| R3-20 | Labeling, accumulation, traceability, failure and dispatch |
| R3-21 | Case state and objectives |
| R3-22 | Preparation and team interactions |
| R3-23 | Asynchronous simulated ROSE and repeat acquisition |
| R3-24 | Patient response, duration, modeled complications |
| R3-25 | Reconciliation and report |
| R3-26 | Endobronchial biopsy case |
| R3-27 | Mediastinal EBUS-TBNA case |
| R3-28 | Peripheral lesion case |
| R3-29 | Metrics, physical instrument integration, expert review |
| R3-30 | End-to-end verification and Quest production release |

Acceptance: specimen identity and geometry persist from acquisition through actual release into a compatible open container; failed capture is possible; instrument exchanges are physical; external simulated laboratory feedback is asynchronous, never a fake final diagnosis. No additional virtual pathology room. Keep generated evidence separate from clinical claims. Full geometry and procedural migration require independent acceptance gates. Existing RC3A remains operational.
