"""GPUSolverSpec -> sim_params translation of the GPU chain options.

Exercises ``LinearSolver._apply_gpu_solver`` / ``_clear_gpu_factory_params`` on a
stub model (no engine, no GPU): the spec fields (cell order, ILU(0) well-row
decoupling, SpMV kernel, preconditioner pattern) must reach ``sim_params``,
invalid values must be rejected before the engine builds a chain, and a solver
re-selection must not inherit them. The tests are skipped on a ``darts.engines``
build whose ``sim_params`` lacks the fields. The orderings module itself is
covered by ``test_linear_solver_orderings.py``.
"""

import pytest

from darts.linear_solvers.orderings import tile_red_black_permutation

N_VARS = 5
N_CELLS = 12  # 4 x 3 grid
N_WELL_BLOCKS = 2


class _Physics:
    n_vars = N_VARS
    engine = None  # LinearSolver._block_size then falls back to n_vars


class _Mesh:
    n_res_blocks = N_CELLS
    n_blocks = N_CELLS + N_WELL_BLOCKS


class _Reservoir:
    mesh = _Mesh()


class _Model:
    platform = "gpu"

    def __init__(self, sim_params, with_mesh=True):
        self.params = sim_params()
        self.physics = _Physics()
        if with_mesh:
            self.reservoir = _Reservoir()


@pytest.fixture()
def sim_params():
    pytest.importorskip("darts.engines")
    from darts.engines import sim_params

    for name in ("cell_order", "ilu0_decouple_rows", "spmv_kernel", "precond_pattern"):
        if not hasattr(sim_params(), name):
            pytest.skip(f"darts.engines built without sim_params.{name}")
    return sim_params


@pytest.fixture()
def model(sim_params):
    return _Model(sim_params)


def _apply(model, spec):
    from darts.linear_solvers import LinearSolver

    solver = LinearSolver(spec, model=model)
    solver._apply_gpu_solver()
    return solver


def _full_perm():
    return tile_red_black_permutation(4, 3, 1, tile=2, n_extra=N_WELL_BLOCKS)


# --- spec -> sim_params ------------------------------------------------------


def test_defaults_leave_engine_defaults(model, sim_params):
    from darts.linear_solvers import AMGXCPRSolverSpec

    _apply(model, AMGXCPRSolverSpec())
    p = model.params
    assert list(p.cell_order) == []
    assert p.ilu0_decouple_rows == 0
    assert p.spmv_kernel == ""  # engine default: cuSPARSE
    assert p.linear_type == sim_params.gpu_gmres_cpr_amgx_ilu


def test_fields_reach_sim_params(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    perm = _full_perm()
    _apply(
        model,
        AMGXCPRSolverSpec(
            cell_order=perm,
            ilu0_decouple_rows=5,
            spmv_kernel="custom",
            schur_elim_count=1,
            schur_elim_rows=[0],
            schur_elim_cols=[1],
        ),
    )
    p = model.params
    assert list(p.cell_order) == perm.tolist()
    assert p.ilu0_decouple_rows == 5
    assert p.spmv_kernel == "custom"
    assert p.schur_elim_count == 1  # combines with the Schur-reduced chain


def test_spmv_kernel_names(model):
    from darts.linear_solvers import AMGXCPRSolverSpec, CuDSSSolverSpec

    _apply(model, AMGXCPRSolverSpec(spmv_kernel="Custom"))
    assert model.params.spmv_kernel == "custom"  # case-insensitive
    _apply(model, AMGXCPRSolverSpec(spmv_kernel="cusparse"))
    assert model.params.spmv_kernel == "cusparse"
    # the kernel is a property of the Jacobian, so every GPU family carries it
    _apply(model, CuDSSSolverSpec(spmv_kernel="custom"))
    assert model.params.spmv_kernel == "custom"
    _apply(model, AMGXCPRSolverSpec())
    assert model.params.spmv_kernel == ""


def test_preconditioner_pattern_names(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    _apply(model, AMGXCPRSolverSpec())
    assert model.params.precond_pattern == 0  # the Jacobian's own
    for value, name in enumerate(AMGXCPRSolverSpec.PRECONDITIONER_PATTERNS):
        _apply(model, AMGXCPRSolverSpec(preconditioner_pattern=name.upper()))
        assert model.params.precond_pattern == value
    with pytest.raises(ValueError, match="preconditioner_pattern"):
        _apply(model, AMGXCPRSolverSpec(preconditioner_pattern="graph"))
    # a re-selection and the fall-back to the engine's default chain do not inherit it
    _apply(model, AMGXCPRSolverSpec(preconditioner_pattern="connections"))
    _apply(model, AMGXCPRSolverSpec())
    assert model.params.precond_pattern == 0
    solver = _apply(model, AMGXCPRSolverSpec(preconditioner_pattern="connections"))
    solver._clear_gpu_factory_params()
    assert model.params.precond_pattern == 0


def test_cell_order_accepts_python_list(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    perm = _full_perm().tolist()[::-1]
    _apply(model, AMGXCPRSolverSpec(cell_order=perm))
    assert list(model.params.cell_order) == perm


def test_cell_order_array_is_stored_as_a_list(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    spec = AMGXCPRSolverSpec(cell_order=_full_perm())
    assert spec.cell_order == _full_perm().tolist()
    assert spec == AMGXCPRSolverSpec(cell_order=_full_perm().tolist())
    assert spec.to_dict()["cell_order"] == _full_perm().tolist()
    spec = AMGXCPRSolverSpec()
    spec.cell_order = _full_perm()  # assigned after construction, as documented
    assert spec == AMGXCPRSolverSpec(cell_order=_full_perm().tolist())
    with pytest.raises(TypeError):
        spec.cell_order = [0.0, 2.9, 1.1]  # no truncation to [0, 2, 1]
    _apply(model, spec)
    assert list(model.params.cell_order) == _full_perm().tolist()


def test_empty_cell_order_is_the_natural_order(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    _apply(model, AMGXCPRSolverSpec(cell_order=_full_perm()))
    _apply(model, AMGXCPRSolverSpec(cell_order=[]))
    assert list(model.params.cell_order) == []


def test_cell_order_without_mesh_is_checked_against_its_own_length(sim_params):
    from darts.linear_solvers import AMGXCPRSolverSpec

    model = _Model(sim_params, with_mesh=False)
    _apply(model, AMGXCPRSolverSpec(cell_order=[2, 0, 1]))
    assert list(model.params.cell_order) == [2, 0, 1]
    with pytest.raises(ValueError):
        _apply(model, AMGXCPRSolverSpec(cell_order=[2, 0, 2]))


def test_reselection_does_not_inherit(model):
    from darts.linear_solvers import AMGXCPRSolverSpec, CuDSSSolverSpec

    _apply(
        model,
        AMGXCPRSolverSpec(
            cell_order=_full_perm(),
            ilu0_decouple_rows=5,
            spmv_kernel="custom",
        ),
    )
    _apply(model, AMGXCPRSolverSpec())
    p = model.params
    assert list(p.cell_order) == []
    assert p.ilu0_decouple_rows == 0
    assert p.spmv_kernel == ""
    # another GPU family carries the same base fields and clears them too
    _apply(model, AMGXCPRSolverSpec(ilu0_decouple_rows=3, spmv_kernel="custom"))
    _apply(model, CuDSSSolverSpec())
    assert p.ilu0_decouple_rows == 0
    assert p.spmv_kernel == ""


def test_clear_gpu_factory_params_resets_everything(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    solver = _apply(
        model,
        AMGXCPRSolverSpec(
            cell_order=_full_perm(),
            ilu0_decouple_rows=5,
            spmv_kernel="custom",
        ),
    )
    solver._clear_gpu_factory_params()
    p = model.params
    assert list(p.cell_order) == []
    assert p.ilu0_decouple_rows == 0
    assert p.spmv_kernel == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ilu0_decouple_rows=-1),
        dict(ilu0_decouple_rows=1.9),
        dict(ilu0_decouple_rows=True),  # not a switch: a threshold of 1 block
        dict(spmv_kernel="custom_f32"),
        dict(spmv_kernel=""),
        dict(cell_order=[0, 1, 2]),  # not every block of the mesh
        dict(cell_order=list(range(N_CELLS + N_WELL_BLOCKS - 1)) + [0]),  # duplicate
    ],
)
def test_invalid_values_raise(model, kwargs):
    from darts.linear_solvers import AMGXCPRSolverSpec

    with pytest.raises(ValueError):
        _apply(model, AMGXCPRSolverSpec(**kwargs))


def test_spmv_kernel_names_are_the_documented_ones():
    from darts.linear_solvers import GPUSolverSpec

    assert GPUSolverSpec.SPMV_KERNELS == ("cusparse", "custom")
