# R4.2B — Model-based bilateral pulmonary mask pathway

Research only. Software integration does not establish anatomical or clinical validation. No model inference on a real patient scan was performed for this milestone.

## Provider and isolation

TotalSegmentator 2.13.0, task total, fast=True, ml=True, CPU, Dataset297, 3 mm inference. The pinned upstream source confirms that Dataset297 is already required by lung_vessels robust cropping, so no extra weight downloads are introduced. The provider returns its labels on the source grid; publication verifies geometry and does not resample. No inference-time fetch, no fallback to threshold anatomy, no persistence of unrelated provider structures. Build provisioning checks the five exact label names in the pinned class map. The existing immutable model manifest, case-scoped configuration and kernel network isolation apply to both passes.

New reconstruction approvals explicitly include airway and lung-lobe scope. Previously authorized/committed airway-only requests remain readable and do not silently gain scope. Provider failure yields a source-bound BLOCKED lung report, while the independently successful airway package remains available.

## Outputs

- lobes.nii.gz: labels 1=LUL, 2=LLL, 3=RUL, 4=RML, 5=RLL (upstream labels 10..14), 0=everything else.
- left-lung, right-lung, whole-lung binary masks in source frame.
- quality.json: physical volumes, connectivity, boundary contact, RAS X centroid-order warning, intensity summary, explicit absent labels, model/threshold disagreement and source/model-manifest identities.
- overlay.json: at most five selected native planes, maximum 256x256 display samples, source and label hashes, adjustable opacity in authenticated workstation. Display sampling is not quantitative geometry; no diagnostic measurements or anatomical orientation asserted.

Dice measures agreement only, not accuracy. Dense voxels included by the provider are not removed by the deterministic HU threshold; this does not prove preservation of pathological structures. Model resolution is 3 mm even though the masks are returned on the CT grid.

## Test and acceptance boundaries

Manufactured fixtures test the filtering contract, exact unions and counts, dense-voxel retention, missing labels, laterality review, disagreement arithmetic, source-frame validation, NIfTI roundtrip, owner-catalogue publication and package integrity. The actual AI execution requires the separately provisioned, weight-attested runtime and an authorized case. Reference masks, expert review and real inference benchmarking remain necessary.

Pinned upstream source:
https://github.com/wasserth/TotalSegmentator/blob/v2.13.0/totalsegmentator/python_api.py
https://github.com/wasserth/TotalSegmentator/blob/v2.13.0/totalsegmentator/map_to_binary.py
