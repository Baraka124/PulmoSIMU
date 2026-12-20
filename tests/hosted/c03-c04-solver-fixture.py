"""Manufactured five-lobe mask, actual Python R6 mechanics and cardio solvers.
Emit the immutable report payloads for independent JavaScript acceptance."""
import json
import numpy as np
from test_r6_coupled_respiration import config, mask
from r6_coupled_respiration import geometry3, mechanics, LOBES
from r6_cardiopulmonary import solve
from test_r6_cardiopulmonary import params

p = config()
p["mechanics"].update(cycles=2, steps_per_cycle=50)
p["inspiration_fraction"] = .4
g = geometry3(mask(), np.eye(4))
frames, summary = mechanics(p, g)
b = dict(schema="pulmo.coupled-respiration-experiment/1", review="PENDING",
         clinical_navigation_allowed=False, lobes=list(LOBES), ct_sha256="a"*64,
         lobes_mask_sha256="b"*64, source_geometry=dict(frame="RAS_MM", knots_superior_mm=g["knots"].tolist(),
         transverse_pivot_RA_mm=g["pivot"].tolist(), acquisition_half_extent_RA_mm=g["half"].tolist()),
         parameters=p, last_cycle=dict(frames=frames, summary=summary,
         total_inspired_ml=sum(x["inspired_ml"] for x in summary.values()),
         total_expired_ml=sum(x["expired_ml"] for x in summary.values()),
         net_volume_drift_ml=sum(x["net_volume_drift_ml"] for x in summary.values()),
         limited_frame_count=sum(x["deformation"]["fit_state"] == "LIMITED" for x in frames)))
q = params()
c = dict(schema="pulmo.cardiopulmonary-experiment/1", review="PENDING",
         clinical_navigation_allowed=False, lobes=list(LOBES), ct_sha256=b["ct_sha256"],
         parameters=q, results=solve(b, q))
print(json.dumps({"b": b, "c": c}, allow_nan=False))
