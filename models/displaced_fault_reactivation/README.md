
## Description
This geomechanical poroelastic model with contact mechanics is single-phase and single-component.
The model contains a single displaced fault, where the slip condition is evaluated using a constant friction coefficient or dynamic friction coefficient evaluated by slip-weakening law or RSF.
The numerical slip solution is compared against the analytical solution. The fault slip is triggered by stress changes induced by pore pressure change,
whereas the pore pressure can be changes by setting uniform depletion or adding a production well.
Geomechanics in this model is based on the quasi-static formulation before the slip, and can be changed to dynamic formulation during the slip.

## Running
`darts main.py` runs the two regression cases (quasi-static, coarse mesh, static and slip-weakening friction)
and compares the fault output with `ref/`. `run_all()` in `main.py` holds the longer cases used for the
DAS (synthetic fiber) study; uncomment `cases += [config]` for the ones to run and call `run_all()`.
Cases run one at a time, each in its own process; the summary lists each case as finished, stopped at
`max_time_steps_num` (exit code 2) or failed.

Case options (`config` dict keys):
- `mode` - `quasi_static` or `mixed` (quasi-static before the slip, dynamic during it)
- `timesteps` - list of reporting step lengths, days
- `depletion` - `{'mode': 'uniform' | 'well', 'value': <bar>}`
- `friction_law` - `static`, `slip_weakening` or `rsf`
- `mesh_file` - `.geo` file in `meshes/`
- `use_pardiso` - use the Pardiso direct solver (needs `pypardiso`), default `False`
- `gravity` - gravity term in the flow/mechanics equations, default `False`
  (the initial equilibrium always includes gravity)
- `top_bc` - top boundary: `roller` (prescribed normal displacement from `data/analytics/yp.csv`, default)
  or `load` (overburden traction)
- `output_folder` - result folder, default `sol_<mode>_<depletion mode>_<friction law>`
- `cache_discretizer` - reuse the cached discretization, default `True`

## Notes
The first run on a mesh writes the processed mesh and discretization to
`cached_preprocessing_<mesh file>[_grav][_topload].pkl`; later runs with the same mesh, `gravity` and
`top_bc` load it instead of discretizing again. Delete the file after changing the mesh geometry.

## Output
This test outputs two groups of VTK files: one for the domain and one for the fault.
All stresses are in bars and tension-positive (negative values are compressive).

The domain output (3D) contains:
- p - pressure, bars
- u_x, u_y, u_z - displacements, m
- v_x, v_y, v_z - particle velocity over the last timestep, m/s
- tot_stress - total stress tensor
- eff_stress - Biot effective stress tensor, tot_stress + B p
- stress - effective stress tensor as computed by the engine from face pressures
- delta_tot_stress, delta_eff_stress - change of the total / effective stress since the initial state
- strain, strain_rate - strain change since the initial state from delta_eff_stress by Hooke's law,
  and its rate, 1/s; extension-positive, shear components are engineering shear strains
- porosity - porosity, dimensionless (0..1)

Tensors are in Voigt order xx, yy, zz, yz, xz, xy.

The fault output (2D) contains:
- g_local - slip value, where 'X' stands for the normal to the fault direction, 'Y' and 'Z' tangential direction
- f_local - traction, with the same magnitudes direction names
- phi - slip cretiria

## Post-processing
All but `plot_friction_law.py` take a result folder as their first argument (default: the `run_all` case
folder):
- `plot.py` - strain and strain rate along vertical (and optionally horizontal) DAS fibers
- `analyze_field.py` - maps, fault contours, probes and histograms around the slip onset for chosen fields
- `plot_slip_area.py` - slipping fault fraction vs time and fault profiles
- `plot_fault_1d.py` - 1D fault profiles (slip, tractions, friction) at chosen fault steps
- `compute_seismic_moment.py` - seismic moment and moment magnitude; takes several folders to compare
- `plot_friction_law.py` - the slip-weakening friction law mu(slip) used by the contact model (no input)
