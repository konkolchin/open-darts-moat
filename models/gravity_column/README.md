# gravity_column: the gravity operator of an absent phase against analytics

A closed vertical column of 1 × 1 × N cells: a gas column of height H in capillary-gravity equilibrium stands on the
closed base under a water-filled seal (`results/setup.png`). Two phases of constant density (850 and 1010 kg/m³), a
constant-K binary flash (0.1 % mutual solubility), Brooks-Corey relative permeability and capillary pressure (entry
pressure 0.1 bar in the sand, 2 bar in the seal), no diffusion, no wells. Each run uses one of two treatments of the
gravity operator `GRAV_OP` of a phase that is absent from a cell:

- `absent_density='zero'`: the open-DARTS default. `ReservoirOperators` fills `GRAV_OP` only for the phases
  present, so an absent phase has density 0 and a gas/water face sees the average ρ_g/2 instead of ρ_g.
- `absent_density='incipient'`: `discretization.terms.absent_phase_density = AbsentPhaseDensity((0.5,))` gives the
  absent phase the density it would have if it formed in the cell, from a two-phase flash at the cell pressure (unique
  for a binary mixture); the operators are in `darts/physics/base/absent_phase_density.py`.

## Analytics

With both phases hydrostatic, p_c(h) = p_e,sand + (ρ_w − ρ_g) g h at height h above the base and s_w follows from
the inverse Brooks-Corey curve (Brooks and Corey 1964; Bear 1972). Gas enters the seal when p_c at the seal face
exceeds p_e,seal, i.e. for H > H* = (p_e,seal − p_e,sand) / ((ρ_w − ρ_g) g) = 121.1 m, the seal capacity of
Berg (1975) and Schowalter (1979). The engines use ΔΦ_g = (p_j − p_i) + ρ̄_g g Δz across a vertical connection,
with ρ̄_g the arithmetic average of the two cell densities (Aziz and Settari 1979); with hydrostatic water above,
gas enters iff p_c,i + (ρ_w − ρ̄_g) g Δz > p_e,seal. With p_c,i at the top cell centre, Δz/2 below the face:

| scheme | ρ̄_g at the seal face | enters for | error against H* |
|---|---|---|---|
| incipient density | ρ_g | H > H* − Δz/2 | Δz/2, the half-cell placement |
| zero density | ρ_g/2 | H > H* − Δz/2 − ρ_g Δz / (2 (ρ_w − ρ_g)) | 6.3 × larger, and of the leaky sign |

Test 2, neutral buoyancy: equal densities and p_c = 0, a gas layer under water. The exact solution is static, so
any gas lifted above the layer is a discretization error.

## Run and results (`python main.py`, about 20 s)

`main.py` sweeps H on grids of 20, 10 and 5 m (`--dz`), runs both schemes for 20 years (`--years`), counts entry as
gas-component mass gained by the seal (> 1 kg, dissolved or free), writes `results/results.csv`,
`results/seal_entry.png` and `results/setup.png`, prints `all runs behave as the discrete analysis predicts: True`
(exit status 1 otherwise) and the number of runs per scheme that contradict the continuum threshold.

| Δz | incipient: predicted / observed entry | zero: predicted / observed entry |
|---|---|---|
| 20 m | > 111.1 m / 120 m | > 58.0 m / 60 m (lowest height run) |
| 10 m | > 116.1 m / 120 m | > 89.5 m / 90 m |
| 5 m | > 118.6 m / 120 m | > 105.3 m / 110 m |

All 62 seal-entry runs behave as predicted. Below its threshold each scheme keeps the equilibrium to 2e-5 in gas
saturation; between its own threshold and the incipient one the zero scheme pushes 80–440 kg of gas into the seal,
where it dissolves; where both schemes enter they agree within 2 %. Neutral buoyancy: the incipient scheme is
static to machine precision, the zero scheme lifts 487 / 244 / 122 kg (Δz = 20 / 10 / 5 m). The zero density of an
absent phase is therefore an inconsistent discretization of the gravity term; the incipient density reproduces the
analytics to within the half-cell error. With impurities the incipient composition needs a rule; `AbsentPhaseDensity`
offers the injected-stream and the binary reference tie-lines and the negative flash (`rule='injected'`, `'binary'`,
`'nfp'`).

## Files

- `model.py`: `Model` (column, physics, analytic initial state, `cell_properties()`; `absent_density` and `face` set
  `discretization.terms.absent_phase_density`). `main.py`: the two tests, the verdict and the figures.
- `approximations.py`: both tests for `upwinding = PPU()` and `IHU()` with the phase-present, incipient and
  saturation-weighted density (`terms.gravity_face_density`).
- `animate_profiles.py`: animations of the column profiles in time for these six approximations.
- Not in the CI model list (`models/run_test_suite2.py`), no reference pickle; `results/` is untracked.

## References

- Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers, London.
- Bear, J. (1972). Dynamics of Fluids in Porous Media. American Elsevier, New York.
- Berg, R. R. (1975). Capillary pressures in stratigraphic traps. AAPG Bulletin 59(6), 939-956.
- Brooks, R. H. and Corey, A. T. (1964). Hydraulic properties of porous media. Hydrology Paper 3, Colorado State
  University, Fort Collins.
- Schowalter, T. T. (1979). Mechanics of secondary hydrocarbon migration and entrapment. AAPG Bulletin 63(5),
  723-760.
