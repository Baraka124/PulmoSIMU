"""R4.1: deterministic technical CT intake QC, not anatomical/clinical validation.

Streams calibrated slices on the native grid. No image metadata text is returned,
no resampling is done and no inference or patient identification is attempted.
"""
import itertools
import math
import numpy as np

SCHEMA = "pulmo.ct-intake-quality/1"
HU_EDGES = [-np.inf, -1024, -950, -500, 0, 300, 1000, np.inf]
HU_LABELS = ["below_-1024", "-1024_to_-950", "-950_to_-500", "-500_to_0",
             "0_to_300", "300_to_1000", "1000_and_above"]

def metadata_indicators(header):
    """Only signal presence; never copy potentially identifying text or extensions."""
    names = [name for name in ("descrip", "aux_file", "intent_name")
             if name in header and bytes(header[name]).strip(b"\x00 ")]
    return {"nonempty_text_fields": names,
            "extension_count": len(getattr(header, "extensions", ())),
            "pixel_identifiers_assessed": False,
            "deidentification_certified": False}

def assess_volume(shape, affine, read_slice, *, metadata, source_sha256, quantity_evidence):
    shape = tuple(int(n) for n in shape)
    a = np.asarray(affine, dtype=np.float64)
    if len(shape) != 3 or min(shape) < 2 or math.prod(shape) > 150_000_000:
        raise ValueError("Unsupported CT geometry")
    if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0,0,0,1], atol=1e-8, rtol=0):
        raise ValueError("Invalid CT affine")
    spacing = np.linalg.norm(a[:3,:3], axis=0)
    if not np.all((spacing >= .001) & (spacing <= 100)):
        raise ValueError("Invalid CT spacing")
    directions = a[:3,:3] / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError("Nonorthogonal CT grid")
    corners = np.asarray(list(itertools.product(*[(-.5,n-.5) for n in shape])))
    world = corners @ a[:3,:3].T + a[:3,3]
    count = 0
    lo,hi = math.inf,-math.inf
    histogram = np.zeros(len(HU_LABELS), dtype=np.int64)
    constant,duplicate = 0,0
    last = None
    for k in range(shape[2]):
        values = np.asarray(read_slice(k), dtype=np.float64)
        if values.shape != shape[:2] or not np.isfinite(values).all():
            raise ValueError("Invalid or nonfinite calibrated CT slice")
        amin,amax = float(values.min()),float(values.max())
        lo,hi = min(lo,amin),max(hi,amax)
        constant += int(amin == amax)
        duplicate += int(last is not None and np.array_equal(last, values))
        # Keep only one prior slice, explicitly copied from a possibly reused reader buffer.
        last = values.copy()
        histogram += np.histogram(values, bins=HU_EDGES)[0]
        count += values.size
    if count != math.prod(shape) or int(histogram.sum()) != count:
        raise ValueError("CT intensity accounting mismatch")
    flags = []
    if metadata["nonempty_text_fields"] or metadata["extension_count"]:
        flags.append("NIFTI_METADATA_PRESENT_REVIEW")
    if lo == hi:
        flags.append("CONSTANT_VOLUME_REVIEW")
    if constant:
        flags.append("CONSTANT_SLICE_REVIEW")
    if duplicate:
        flags.append("REPEATED_ADJACENT_SLICES_REVIEW")
    ratio = float(spacing.max()/spacing.min())
    if ratio > 3:
        flags.append("ANISOTROPIC_GRID_REVIEW")
    if histogram[0]:
        flags.append("BELOW_MINUS_1024_PRESENT_REVIEW")
    # Not a clinical adequacy threshold: only an indication that the declared HU data
    # has no samples in a broad low-density interval commonly encountered in chest CT.
    if histogram[1:3].sum() == 0:
        flags.append("NO_LOW_DENSITY_HU_SAMPLES_REVIEW")
    return {
        "schema":SCHEMA, "source_sha256":source_sha256,
        "technical_status":"PASS_WITH_REVIEW_FLAGS" if flags else "PASS",
        "shape":list(shape), "voxel_count":int(count), "slice_count":shape[2],
        "spacing_mm":spacing.tolist(), "voxel_volume_mm3":abs(float(np.linalg.det(a[:3,:3]))),
        "native_extent_mm":(spacing*np.asarray(shape)).tolist(),
        "ras_bounds_mm":{"min":world.min(axis=0).tolist(),"max":world.max(axis=0).tolist()},
        "voxel_axis_directions_ras":directions.T.tolist(),
        "orientation_determinant":float(np.linalg.det(directions)),
        "spacing_ratio":ratio, "quantity":"HU", "quantity_evidence":quantity_evidence,
        "intensity_range":[lo,hi],
        "hu_histogram":[{"interval":label,"voxels":int(n)} for label,n in zip(HU_LABELS,histogram)],
        "constant_slices":constant,"identical_adjacent_slice_pairs":duplicate,
        "metadata":metadata, "review_flags":flags,
        "resampling_performed":False, "clinical_navigation_allowed":False,
        "anatomical_coverage_validated":False, "deidentification_certified":False,
        "limitations":["Technical checks only; HU declaration does not establish scanner calibration.",
                       "Histogram bins are descriptive, not segmented structures or disease measurements.",
                       "RAS bounds are voxel-edge field of view, not lung boundaries.",
                       "Metadata presence flags do not establish absence or presence of identifiers."]
    }

def assess_image(image, affine, *, source_sha256, quantity_evidence):
    return assess_volume(image.shape, affine, lambda k:image.dataobj[:,:,k],
                         metadata=metadata_indicators(image.header),
                         source_sha256=source_sha256, quantity_evidence=quantity_evidence)
