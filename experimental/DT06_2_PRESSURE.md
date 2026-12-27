# DT.06.2 pressure-dependent hydraulic closure

Run from the root with Node 24.

    node --test tests/hosted/dt06-pressure.test.cjs
    node tests/hosted/dt06-pressure-evidence.mjs > experimental/DT06_2_EVIDENCE.json

The experimental module exports pressureClosure({seed,grid}). Call the returned
function with inlet, outlet and external pressures in mmHg. It accepts a forward
head of 0.1 to 40 mmHg and transmural endpoints within -10 to 40 mmHg.
These are engineering bounds. The sweep covers six example states only.

For each lobe, the existing nonlinear network solver updates recruitment,
radius and viscosity to equilibrium. The code checks nodal balance,
boundary flows, resistance dissipation and recruited capillary volume.
Raw and volume-scaled conductances use m³/(Pa s). Volume scaling fixes
multiplicity once from recruited volume at 15/6/0 mmHg. Changes in volume
are recorded as a signed withdrawal from an implied reservoir. A future
coupled integrator must debit that reservoir and handle storage over time.

The dimensionless candidate factor multiplies the existing physical grid-8
lobar coefficient by G(current)/G(reference) for the chosen graph.
The reciprocal aggregate factor represents relative resistance. This shares
the absolute reference by design. Retain the unanchored results as structural
uncertainty. When coupling, replace the existing recruitment multiplier to
avoid counting recruitment twice.

Across nine generated seeds at reference pressure the grid-4/grid-8 ratio
was 1.438–1.595 raw and 1.450–1.598 after recruited volume scaling.
Anchored ratios equal one by construction. For the other 45 comparisons
they ranged from 0.99534 to 1.00063. The maximum relative conservation
residual was 7.76e-9. All data are synthetic. Absolute resistance remains
uncertain. This standalone quasi-steady study leaves the production solver,
locked criteria and prior structural failures unchanged. Reciprocal coupling
and forecast retesting remain open.
