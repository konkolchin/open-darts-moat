# elastic_wave_3d: plane impulse in 3D anisotropic media

Convergence of the pm_discretizer + `engine_pm_cpu` elastodynamics (backward Euler, Newmark, generalized-α, Bathe) for
rectangular and smooth (sin⁴) pulses on hexahedral and tetrahedral meshes, in physical and in spectral space.

## Setup

- **Box** [0, L]³, L = 1 km, roller walls, ρ = 2000 kg/m³, stiffness of Schoenberg & Helbig (1997) rotated by Rz·Ry·Rx.
- **Media**, with s = n·(x − centre):

  | medium | layers | direction n | slab | c Δt / h |
  |---|---|---|---|---|
  | `homogeneous` | Rz30·Ry40 (all 21 C_IJ ≠ 0) | (1, 2, 2)/3 | \|s\| < L/8 | 0.3 |
  | `two_layer` | the same below z = L/2; Rz60·Ry(−30) at half the stiffness above | e_z | −9L/32 < s < −L/32 | 0.39 |

- **Impulse** at t = 0: u = 0, v = A g f(s) in the slab, where g is the qP polarisation. It ends 0.05 L before the walls.
- **Exact solution** (`analytics.impulse`): v = Σ_j a_j f(t − d_j − p_j·x), a sum of plane waves.
  - Two half pulses leave the slab along ±n with the Christoffel speed c: ρc²g = Γ(n)g, Γ_ik = C_ijkl n_j n_l.
  - At the interface the forward one splits into three reflected and three transmitted modes with the displacement
    amplitudes R = (Z₁+Z₂)⁻¹(Z₁−Z₂) and T = I + R, Z = (ρΓ(n))^½. Here R = (0.196, −0.060, −0.006) and
    T = (1.157, −0.286, −0.116) for (qP, qS1, qS2). Two thirds of the pulse cross the interface before t_end.
- **The walls do not affect the results.** Signals of the walls and of the slab edges travel along the axis i with at
  most the qP speed c_i. Everything is measured in the box |x_i − L/2| < L/2 − 0.05 L − L/16 − 1.1 c_i t_end, which they
  do not reach before the end of the run. This limits the travel distance to c t_end ≈ 0.15–0.2 L.
  Check on the coarsest grids: stuck or free walls change the measured velocities by < 3·10⁻⁵ of the amplitude
  (backward Euler: 10⁻³), a slab ending 0.025 L before the walls by < 3·10⁻⁴ (2·10⁻³).

## Run

```bash
python main.py --medium two_layer --mesh hex --n 128     # all pulses and schemes on one mesh
python convergence.py --medium homogeneous --mesh tet    # study + figures (runs found in results/ are reused)
python convergence.py --medium homogeneous --mesh tet --kv  # Kelvin-Voigt damping study (below)
```

A run takes from 1 min (16³ hex) to 2.5 h and 60 GB (48³ tetrahedra, 0.5 M cells).

`convergence.py` writes four figures per medium and mesh into `results/`:

| figure | content |
|---|---|
| `*_profiles_<pulse>.png` | velocity along s at four times, every scheme against the exact solution (finest grid) |
| `*_convergence.png` | relative L1, L2, L∞ errors at t_end vs h, with the order between the two finest grids |
| `*_spectra.png` | the same in spectral space (Hann-windowed forward part s > 0): amplitude spectra of the schemes and the exact one; error spectra on every grid; order per wavelength |

With `--kv` it runs the Kelvin-Voigt damped variants `<scheme>_kv<q>` of Newmark, generalized-α and Bathe
(q = 0.1 on every grid; Newmark q = 0.02–0.5 on the grid `SWEEP_N`) into `*_kv.json` and writes:

| figure | content |
|---|---|
| `*_kv_profiles_<pulse>.png` | velocity at t_end on `SWEEP_N`: every damped variant (solid), its damped exact solution (dotted), the undamped scheme and the exact solution |
| `*_kv_convergence.png` | relative L1, L2, L∞ errors of the undamped (solid) and damped (dashed, q = 0.1) schemes, and the L2 error against the damped exact solution |
| `*_kv_sweep.png` | Newmark on `SWEEP_N`: errors vs q; spectral damping \|V_q\| / \|V_0\| against that of the damped exact solution |

Regression: `run_test([medium, overwrite])` compares the profiles of a 16³ hex run with `ref/<medium>.json` (25 s each).

## Results

Relative L2 error at t_end on the finest grid (order between the two finest grids):

| medium | mesh | n | pulse | backward Euler | Newmark | generalized-α | Bathe |
|---|---|---|---|---|---|---|---|
| `homogeneous` | hex | 16–64 | rect | 0.246 (0.45) | 0.201 (0.70) | 0.193 (0.77) | 0.198 (0.60) |
| `homogeneous` | hex | 16–64 | smooth | 0.166 (0.78) | 0.038 (1.97) | 0.041 (1.96) | 0.035 (1.98) |
| `homogeneous` | tet | 16–48 | rect | 0.268 (0.34) | 0.295 (0.23) | 0.243 (0.53) | 0.291 (0.12) |
| `homogeneous` | tet | 16–48 | smooth | 0.206 (0.74) | 0.053 (2.09) | 0.055 (2.08) | 0.048 (2.13) |
| `two_layer` | hex | 32–256 | rect | 0.169 (0.26) | 0.183 (0.28) | 0.177 (0.31) | 0.173 (0.47) |
| `two_layer` | hex | 32–256 | smooth | 0.072 (0.87) | 0.005 (2.00) | 0.005 (2.00) | 0.004 (2.01) |
| `two_layer` | tet | 16–48 | rect | 0.254 (0.24) | 0.327 (-0.14) | 0.262 (0.45) | 0.314 (-0.22) |
| `two_layer` | tet | 16–48 | smooth | 0.263 (0.61) | 0.090 (1.66) | 0.096 (1.59) | 0.080 (1.72) |

- **Smooth pulse:** Newmark, generalized-α and Bathe converge with order 2 and backward Euler approaches order 1, in
  L1, L2 and L∞. The two-layer tetrahedra are still pre-asymptotic (orders 1.2–1.7): the hex grids show the same
  orders at the same errors 0.22–0.10 (n = 32–56), and the errors do not change without the stiffness contrast.
- **Rectangular pulse:** the norms converge slowly, as expected for a discontinuity. The second-order schemes ring,
  backward Euler smears.
- **Spectra:** the resolved wavelengths of both pulses converge with the order of the scheme. For the rectangular
  pulse this holds on the hex grids (1.5–2, with peaks at the notches of its spectrum); on tetrahedra its edges cut
  the cells and the orders are erratic (0.5–3).

## Kelvin-Voigt damping

`kv_damping = q` adds q K (uⁿ⁺¹ − uⁿ) per engine call, i.e. the viscosity η = q Δt (Bathe: two calls over Δt/2,
η = q Δt/2): first order in Δt. To leading order in η, the damped exact velocity is the exact one blurred in time by
a Gaussian of variance η t and evaluated at t + η/2 (`analytics.pulse(..., sigma)`; any layering, as long as η is
uniform). Results for q = 0.1 on the finest grids:

| medium | mesh | smooth pulse, L2 (order) | rect pulse, L1 / L2 / L∞ |
|---|---|---|---|
| `homogeneous` | hex | 0.038 (1.97) → 0.035 (1.84) | 0.19 / 0.20 / 0.64 → 0.14 / 0.17 / 0.61 |
| `homogeneous` | tet | 0.053 (2.09) → 0.046 (1.99) | 0.26 / 0.29 / 1.43 → 0.19 / 0.21 / 0.70 |
| `two_layer` | hex | 0.0049 (2.00) → 0.0083 (1.20) | 0.16 / 0.18 / 0.58 → 0.09 / 0.14 / 0.54 |
| `two_layer` | tet | 0.090 (1.66) → 0.075 (1.58) | 0.32 / 0.33 / 1.42 → 0.22 / 0.23 / 0.63 |

(Newmark, undamped → damped.)

- **Smooth pulse:** the damping error is first order, η ∝ h. It shows only where the discretization error is small
  (two-layer hex: order 1.2); elsewhere it stays below it and q = 0.1 even lowers the error slightly. Against the
  damped exact solution the damped schemes keep the undamped orders (1.9–2.0 on hex), so KV acts exactly as the
  viscosity η.
- **Rectangular pulse:** KV damps the ringing: L1 and L2 fall by 10–45 %, on tetrahedra L∞ by 30–55 %. The jagged
  profiles on the rotated homogeneous hex grid persist even at q = 0.5, where the damped exact solution is smooth.
- **Bathe** gets half the viscosity of Newmark and generalized-α at the same q.

## Limitations

- The measurement box confines the pulse to L/4, so it spans only n/4 cells. The two-layer hex meshes therefore
  refine along z only (24 cells across).
- On tetrahedra pm_discretizer fails where a stiffness interface meets a wall, so layer 2 ends 0.05 L before the walls,
  and with stretched cells, so the tetrahedra are isotropic and the two-layer study stays coarse.
- Rectangular pulse edges lie between cell centres only on hex grids with n = 8m (homogeneous) or 32m (two-layer).
