# R5 candidate surface fidelity

Audit: the R4 atlas uses native binary-mask Lewiner 0.5 iso-surfaces with zero padding and no smoothing. At spacing 0.543 x 0.543 x 2 mm, terraces are expected. GLB already includes area-weighted vertex normals. Missing lobes are a separate source/face-budget issue.

Opt-in export(..., display_refinement=True) writes atlas-display.glb separately; native atlas.glb, STL, mask, network and solver artifacts remain unchanged. Candidate uses physical-mm bounded Taubin relaxation, no new connectivity, global signed-volume drift <=2%, no flipped or degenerate faces. Open or rejected candidates fall back to native. These checks do not prove self-intersection absence, local anatomical fidelity or clinical validity.

Not yet wired into hosted worker or viewer; do not promote display geometry to measurement or solver input. Next: test on source masks with scikit-image, compare signed-distance field resampling and surface distance/roughness metrics, review missing lobes and multi-label interfaces, add manifest and viewer selection, then authenticated acceptance. Do not treat 2% volume drift as a validated clinical threshold.
