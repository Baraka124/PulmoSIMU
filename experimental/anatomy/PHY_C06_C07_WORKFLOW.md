# PHY-C06 / PHY-C07: case-linked coupling and numerical studies

## Preparation
Export the active computational case TAR. Use a reviewed native binary
tissue NIfTI mask in the same CT frame. Supply a JSON configuration with
`roi` (three half-open native index bounds), `tissue_sha256` (digest of the
reviewed tissue mask) and `operator_tissue_attested: true`.

```sh
python case_fsi_preparation.py case.tar tissue.nii prepared-fsi preparation.json
```

The exact shared CT crop is retained. The fluid and solid must be nonempty,
disjoint and face-connected, with conforming paired faces and within the
existing coupled solver's element limits. The generated interface.json
lists actual face pairs, interface area and solid seam nodes. Review the
domains and interface before prescribing material properties or boundaries.

## Coupled experiment

Supply config JSON with preparation_sha256 (digest of fsi-preparation.json),
interface_sha256, and experiment (the explicit configuration accepted by
fsi_workflow.py). Mesh hashes and all interface pairs must match the preparation.
Provide fluid inlet/outlet patches, viscosity and density, solid Young's
modulus and Poisson ratio, zero displacement constraints including the
rigid seam, coupling relaxation, tolerance and iteration budget, and explicit
operator attestation.

```sh
python case_fsi_experiment.py prepared-fsi result-fsi coupled-config.json
```

Inspect coupled-fields.npz and case-fsi.json locally. Import the generated
case-physiology.json and case-physiology-view.json together into the active
case's Physiology workspace. This shows computed solid boundary deformation,
owning-element von Mises stress, interface residual and fluid patch fluxes.

## Deterministic sensitivity

Supply JSON with baseline (the complete coupled config), perturbations (one
to four allowed parameters, each with explicit lower and upper values
bracketing the scalar baseline) and operator_range_attested: true. Allowed
parameters: young_modulus_Pa, poisson_ratio, viscosity_Pa_s, density_kg_m3.

```sh
python case_numerical_study.py sensitivity prepared-fsi sensitivity-result sensitivity-config.json
```

The study executes 1 + 2*n actual coupled simulations and records each
experiment manifest, secant sensitivity, relative changes and observed ranges.
Failures are not substituted by fabricated values.

## Stokes refinement comparison

Prepare a native airway volume domain with refinement factors 1 and 2 (or
1, 2, 4 if the solver budgets permit). Review and approve the domain stage.
Use config containing geometry_manifest_sha256, experiment (the physical
oriented plane selections and explicit fluid properties accepted by
stokes_convergence.py), relative_tolerance and absolute_tolerance_m3_s.

```sh
python case_numerical_study.py convergence prepared-airway geometry-package comparison-result comparison-config.json
```

The physical boundary plane area and centroid are checked across the mesh
family. The finest pair is compared against user-supplied flux tolerances.
This is not certification of asymptotic convergence. No anatomical, statistical
or clinical uncertainty estimate is inferred.

## Limits

Local Python execution only. No automatic tissue segmentation, transient ALE
coupling, physiological calibration, probabilistic uncertainty or backend
dispatch is implied. Full numerical fields remain in the experiment package.
