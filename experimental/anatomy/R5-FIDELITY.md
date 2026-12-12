# R5 candidate surface fidelity

Audit: the R4 atlas uses native binary-mask Lewiner 0.5 iso-surfaces with zero padding and no smoothing. At spacing 0.543 x 0.543 x 2 mm, terraces are expected. GLB already includes area-weighted vertex normals. Missing lobes are a separate source/face-budget issue.

Opt-in export(..., display_refinement=True) writes atlas-display.glb separately; native atlas.glb, STL, mask, network and solver artifacts remain unchanged. Candidate uses physical-mm bounded Taubin relaxation, no new connectivity, global signed-volume drift <=2%, no flipped or degenerate faces. Open or rejected candidates fall back to native. These checks do not prove self-intersection absence, local anatomical fidelity or clinical validity.

Not yet wired into hosted worker or viewer; do not promote display geometry to measurement or solver input. Next: test on source masks with scikit-image, compare signed-distance field resampling and surface distance/roughness metrics, review missing lobes and multi-label interfaces, add manifest and viewer selection, then authenticated acceptance. Do not treat 2% volume drift as a validated clinical threshold.

## R5.02–R5.04 candidate
The opt-in export now tries a cropped, zero-padded metric signed distance field and linear resampling for lobes, followed by Lewiner zero isosurface and native topology-signature, volume and bidirectional nearest-vertex guards. The grid preserves native axis resolution and bounds memory; oversized crops fall back. Thin airway/vascular layers retain their native connectivity and use bounded relaxation only. Resampling and relaxation are alternative candidates, not compounded. Independent lobe surfaces are not yet checked for mutual overlap or gaps. No missing lobes are invented. The nearest-vertex guard is not an exact Hausdorff measure. Production and hosted viewer are unchanged. Extraction integration requires scikit-image and source CT tests.
