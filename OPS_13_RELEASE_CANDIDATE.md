# OPS-13 release candidate — scope freeze
OPS-11: structured quantitative evidence inspectors for geometry, branch
morphometry, domain and solver diagnostics, in addition to the existing
CT, surface, graph and time traces.
OPS-12: authenticated, integrity-checked case evidence export; two explicit
retries per failed anatomy or experiment with unchanged lineage; no automatic
restart of terminal errors or replacement of published artifacts.
OPS-13: final build and synchronized release acceptance. User case remains
untouched. No implicit reconstruction or inferred boundary conditions.
Current release scope: airway lumen CT -> normalized CT -> model mask ->
surface -> branch/section geometry -> bounded voxel-derived numerical domain
-> steady network, transient RC, Stokes/limited Navier-Stokes. Export verified
individual artifacts and JSON evidence inventory. Imported haemodynamic,
solid, FSI and other engines are not hosted in this release. Full-volume
inference, actual segmentation quality, case-specific mesh and solver
convergence, browser GPU rendering, resource benchmarking and clinical
validation are deferred to the later acceptance campaign. This is a
research release candidate, not a clinically validated system.
Freeze new feature scope after acceptance; address defects only.
