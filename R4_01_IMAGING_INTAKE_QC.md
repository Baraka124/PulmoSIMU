# R4.1 — Native-grid medical image intake and technical QC

## Scope
The existing CT normalizer remains authoritative. Accepted inputs: classic single-frame CT DICOM directory or ZIP, single-file NIfTI and gzip NIfTI. NIfTI requires explicit operator HU declaration. Other modalities and unsupported geometries remain rejected. Neither source data nor identifiers are published.

The new QC calculation streams every calibrated native-grid slice, preserving the source affine and SHA-256; it reports voxel counts, spacing, native extent, RAS voxel-edge bounds, axis directions, HU histogram, constant and identical adjacent slices, and nonempty NIfTI metadata-field names (never values). The report is bound to the normalized source checksum and the authenticated hosted workflow exposes results beside the existing dimensions. Legacy cases disclose that new QC evidence was not recorded. No clinical readiness, de-identification certification, automatic segmentation, or anatomy validation is granted.

Report schema: `pulmo.ct-intake-quality/1`, nested in `pulmo.imaging-intake/1.normalized.quality`. Review flags are advisory technical evidence, never clinical adequacy judgments. Original input is retained by the existing private receipt system; normalization and QC are non-destructive. Any header metadata may contain identifying information; human privacy review remains mandatory before use.

## Acceptance
- Native geometry and source integrity preserved; technical QC rejects nonfinite values, invalid frames or unsupported grid.
- Complete voxel histogram accounts for every sample; warnings are explicit, not inferred anatomical labels.
- Native DICOM directory/ZIP and NIfTI intake use the same QC function; synthetic regression fixtures exercise both.
- Hosted workflow binds the report to case and normalized source identity; new cases fail closed if QC evidence is absent, existing cases can remain legacy.
- No patient or research scan, personal metadata, source fingerprints or patient-specific numerical outputs are committed to this public repository.

R4.2 segmentation remains a distinct milestone, including model provenance and independent mask acceptance.
