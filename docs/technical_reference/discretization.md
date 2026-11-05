# Discretization and approximations

`model.discretization` is the place where a model chooses its discretizations and
approximations and sets their parameters: the flow flux family, the advective face value,
single flux and accumulation terms, the mechanics discretizer and its options, the contact
solver and the time integration of the flow equations. It selects and parametrizes the
existing implementations; it does not change them.

```python
from darts.discretization import MPFA, WENO2

class Model(DartsModel):
    def __init__(self):
        super().__init__()
        self.discretization.flux = MPFA()
        self.discretization.transport = WENO2(face_bound=4.0)
        self.discretization.terms.permporo = True
        ...
```

## What can be set

Each approximation is a class that carries its parameters; a choice is an instance of it.
A term is a bool, or a scalar for which 0 switches it off. `None` everywhere means *keep
what is stored*: the native value in brackets, or a value written the legacy way.

```text
model.discretization : DiscretizationSpec
├─ flux: TPFA() | MPFA() | None                  [tpfa]   engine family; the reservoir builds the stencils
├─ transport: SPU() | WENO2(...) | None          [spu]
│    WENO2.epsilon [1e-12], power [2], bound_fallback [True], face_bound [2.0; 0 = no bound]
│    WENO2.condition_limit [1e8; inf = no limit], max_candidates [16; at most 64]
├─ terms: TermsSpec
│    permporo [False], phase_existence_tolerance [1e-6]
│    fickian_energy_transport [True], potential_energy_gravity [0.0 = off]
├─ mechanics: MechDiscretizer(...) | PMDiscretizer(...) | None      THMCModel only
│    both: neumann_boundaries_grad_reconstruction [True]
│    MechDiscretizer: gradients_extended_stencil [False]  (poroelasticity only)
│    PMDiscretizer: scheme ['default'], min_alpha_stabilization [0.01; 0 = no floor]
├─ contact: ContactSpec
│    solver ['return_mapping'] | 'flux_from_previous_iteration'
├─ time: TimeSpec
│    flow: BackwardEuler() | BDF2(max_step_ratio [1.5])
└─ limiter: NoLimiter() | MOOD(tolerance [1e-3], max_passes [10]) | None    [none]
```

The registries `FLUX`, `TRANSPORT`, `MECHANICS`, `FLOW_TIME` and `LIMITER` map names to classes, for
models that take a string argument: `self.discretization.transport = TRANSPORT[name]()`.
Field meanings and native values are in the class docstrings. A misspelt attribute, a wrong
type or an out-of-range value raises `TypeError` or `ValueError` naming the field.

## When settings take effect

| Field | Consumed | Set it |
|---|---|---|
| `flux`, `transport` and the WENO2 `condition_limit`, `max_candidates`, `terms.potential_energy_gravity` | once, in `init()` (engine class, WENO2 geometry, `init_wells()`) | before `init()` |
| WENO2 `epsilon`, `power`, `bound_fallback`, `face_bound`; `terms.permporo`, `phase_existence_tolerance`, `fickian_energy_transport` | at every assembly | any time; an edit applies from the next `run()` or `update_discretization()` |
| `mechanics` and its options | when the reservoir computes its stencils, in the constructor | in a `THMCModel` subclass before `super().__init__()`; `self.discretizer_name = 'pm_discretizer'` is the short form |
| `contact.solver` | `THMCModel.reinit()`, after the equilibrium stage | before `reinit()` |
| `time.flow` | `engine.init()` | before `init()` |
| `BDF2.max_step_ratio` | at every assembly | any time |
| `limiter` | `engine.init()` | before `init()` |
| `MOOD.tolerance`, `max_passes` | at every step | any time |

A field changed after its consumer ran raises at the next sync (`reset()`, the start of
`run()`, or `update_discretization()`). A model with its own Newton loop calls
`update_discretization()` to apply live edits.

`print_config()` lists the configuration the engine runs, each value followed by its
source when the spec does not set it. `darts.discretization.effective(model)` returns the
same configuration as a spec; its `to_dict()` is the key for caches and traces, while
`model.discretization.to_dict()` is the request as written. Persist specs with
`to_dict()`.

## Support checks

The engine family decides what is implemented. A request the engine would ignore raises
`UnsupportedApproximationError` (a `NotImplementedError` and a `ValueError`) before the
expensive setup, listing every problem at once; defaults pass on every engine.
`darts.discretization.support_table()` prints the table:

| request | tpfa_cpu | tpfa_gpu | mpfa_cpu | elastic | pm |
| --- | --- | --- | --- | --- | --- |
| `flux` | yes | yes | yes |  |  |
| `transport=weno2` | yes |  | yes |  |  |
| `terms.permporo` | yes | yes |  |  |  |
| `terms.phase_existence_tolerance` | yes | yes | yes |  |  |
| `terms.fickian_energy_transport=True` | yes | yes |  |  |  |
| `terms.fickian_energy_transport=False` | yes |  | yes | yes |  |
| `terms.potential_energy_gravity` | yes | yes |  |  |  |
| `kinetics and sources (KIN_OP)` | yes | yes |  |  |  |
| `molecular diffusion` | yes | yes | yes |  |  |
| `velocity reconstruction and dispersion` | yes | yes |  |  |  |
| `DFM wells` | yes |  |  |  |  |
| `mechanics` |  |  |  | yes | yes |
| `contact.solver` |  |  |  |  | yes |
| `time.flow=bdf2` | yes |  | yes |  |  |
| `limiter=mood` |  |  | yes |  |  |

Besides the table, `init()` checks that the reservoir's connection list matches the flux
family, `THMCModel` checks that the physics, the reservoir and the spec name the same
mechanics discretizer and that the options reached the discretizer before its stencils
were computed, and `reinit()` checks the contact solver against what the contacts hold
(`flux_from_previous_iteration` needs the `PENALIZED` normal condition, no rate-and-state
friction and no radiation damping).

## Time integration of the flow equations

`time.flow = BDF2()` integrates the mass and energy balances with the variable-step,
second-order backward differentiation formula on the TPFA and MPFA CPU engines. With
`w = dt_n/dt_{n-1}` it is backward Euler with fluxes and sources multiplied by
`dt (1+w)/(1+2w)` plus a residual term `-w^2/(1+2w) (A^n - A^{n-1})` of the accumulations
of the two previous levels, so the Jacobian keeps its structure.

- The first step after `init()`, a restart or `reset()` is backward Euler, and so is a step
  longer than `max_step_ratio` times the previous one. `run()` caps the step growth
  (`dt_mult`) at `max_step_ratio`; a cut keeps the history. The default 1.5 lies well below
  the zero-stability bound 1 + sqrt(2).
- After a discontinuity such as a change of well controls, a driver can set
  `engine.time_history_valid = False` to take one backward Euler step.
- Not available with the GPU and the mechanics engines, with the adjoint, or with DFM
  wells. An `apply_rhs_flux()` override that multiplies by `dt` must multiply by
  `engine.flux_dt` instead and set `rhs_flux_dt_is_multiplier = True`.
- BDF2 is not monotone: behind a sharp front it extrapolates the last jump, and where the
  displaced phase is immobile the overshoot stays; `limiter = MOOD()` bounds it. The well
  volumes in `time_data` are rates times step length and do not balance the accumulation
  exactly under BDF2. A custom Newton loop must end on an assembly at the accepted state,
  as `NewtonSolver` does.

## A posteriori limiter

`limiter = MOOD()` (multi-dimensional optimal order detection) checks every converged step
of the MPFA CPU engine. A reservoir cell whose phase saturations leave the range of the old
values within two rings of reservoir neighbours by more than `tolerance` drops one order,
and the step is solved again from its last state until no troubled cell can drop; after
`max_passes` such solves the troubled cells drop to their lowest order at once:

- level 2, the requested schemes; level 1, backward Euler; level 0, backward Euler and SPU.
  A level that would not change the step (backward Euler in a backward Euler step, SPU
  without WENO2) is skipped. A connection uses the lower level of its two cells, so a step
  stays conservative: BDF2 keeps its history per connection, advective and diffusive, and a
  connection on backward Euler drops its share; a cell's sources follow its own level.
- A cell starts each step one level above where it ended the previous accepted one.
- Where no cell is troubled the result is the unlimited scheme, bit for bit, and so keeps its
  order in smooth regions; at fronts the order drops locally, as with any bounded scheme.
- The bound is on saturations rather than compositions: with phases of different
  compressibility a pressure rise alone changes the composition of a cell that one phase
  cannot leave. Compressibility still moves saturations a little; `tolerance` absorbs it.
- MOOD falls back to backward Euler with SPU and cannot do better than that scheme: with
  multi-point fluxes of a strongly anisotropic tensor on triangles, SPU itself gives the
  front a sawtooth of spurious extrema, which only a monotone flux removes.
- The repeated solves cost Newton iterations: about 1.4-1.6 times those of backward Euler
  with WENO2 on the quarter five-spot of `models/2ph_do_thermal_mpfa`.

## Legacy spellings

| Legacy | Now |
|---|---|
| `params.transport_scheme = sim_params.weno2`, `params.weno_*` | `discretization.transport = WENO2(...)` |
| `params.enable_permporo`, `params.phase_existence_tolerance` | `discretization.terms.permporo`, `.phase_existence_tolerance` |
| `init(discr_type='mpfa')` | `discretization.flux = MPFA()`; the argument still works and must agree |
| `self.discretizer_name = ...` | `discretization.mechanics = PMDiscretizer(...)`; the name is an alias |
| `set_scheme_pm_discretizer('stabilized')` | `PMDiscretizer(scheme='apply_eigen_splitting_new', min_alpha_stabilization=0.5)` |
| `reservoir.grav_acceleration_for_spe = g` | `discretization.terms.potential_energy_gravity = g` |

Direct writes to `sim_params` still work and emit a `DeprecationWarning` at the user's
line; `sim_params` is being phased out. A direct write that disagrees with an explicit spec
value raises *set it in one place*.

## Adding an approximation

1. A `@dataclass(slots=True)` class in `darts/discretization/specs.py` with a `NAME`, its
   parameters (`None` where the value already has storage) and `validate()`; add it to its
   registry.
2. For each stored field, an entry `(attribute, spec path, to C++, from C++)` in the
   binding (`_params_pairs` or the class's `pairs()`) and its native value in `NATIVE`;
   a setup field is frozen at its consumer.
3. A row in `SUPPORT` and its request in `_requested()`.
4. Extend `tests/test_discretization.py`: the native values, the support table, the
   binding.
