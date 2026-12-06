"""discretization.terms.phase_existence_ramp: the diffusion of a phase fades out continuously below
ramp * phase_existence_tolerance instead of stopping at the tolerance, and the super CPU engine's Jacobian of the
weighted term matches central finite differences of its residual.

``models/2ph_comp_solid`` with its diffusion coefficients raised from 1e-9 to 1 (m2/day, the unit the engine takes),
so that diffusion dominates the Jacobian blocks the check looks at. The water phase's UPSAT_i * UPSAT_j lies between 0.05 and 0.1 after 30 days, inside the
ramp of width 1e5 * 1e-6 = 0.1, where the weight and its derivative are both far from 0 and 1.
"""

import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"
RAMP = 1e5


@contextmanager
def diffusive_model_copy(tmp_path):
    folder = tmp_path / "2ph_comp_solid"
    shutil.copytree(
        MODELS / "2ph_comp_solid",
        folder,
        ignore=shutil.ignore_patterns("__pycache__", "output*", "ref"),
    )
    source = (folder / "model.py").read_text()
    assert source.count("np.ones(nc) * 1e-9") == 2
    (folder / "model.py").write_text(
        source.replace("np.ones(nc) * 1e-9", "np.ones(nc) * 1.0")
    )
    cwd, path = os.getcwd(), list(sys.path)
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    sys.modules.pop("model", None)
    try:
        yield folder
    finally:
        os.chdir(cwd)
        sys.path[:] = path
        sys.modules.pop("model", None)


def test_ramped_diffusion_jacobian_matches_finite_differences(tmp_path):
    with diffusive_model_copy(tmp_path):
        from model import Model

        m = Model()
        m.init(platform="cpu")
        m.set_output(output_folder=str(tmp_path / "output"))
        m.run(days=30.0, save_well_data=False, save_reservoir_data=False, verbose=0)
        e, dt = m.physics.engine, 0.5
        nv, nb = e.get_n_vars(), m.reservoir.mesh.n_res_blocks
        assert m.params.phase_existence_ramp == 0  # off by default

        def assemble(ramp):
            m.discretization.terms.phase_existence_ramp = ramp
            m.update_discretization()  # a live field, as at the start of run()
            assert m.params.phase_existence_ramp == ramp
            e.assemble_linear_system(dt)
            return np.array(e.RHS, copy=True)[: nb * nv], np.array(
                e.jac_vals, copy=True
            ).reshape(-1, nv, nv)

        r0, j0 = assemble(0.0)
        r1, j1 = assemble(RAMP)
        change = np.abs(r1 - r0).reshape(nb, nv).max(axis=1)
        change[[0, nb - 1]] = 0
        cell = int(np.argmax(change))
        assert change[cell] > 1e-6, "the ramp leaves the residual unchanged"
        # a connection of the probed cell lies inside the ramp, where dw/dP is nonzero
        ops = m.physics.reservoir_operators[0]
        n_ops = e.get_n_ops()
        ups = np.array(e.op_vals_arr, copy=True).reshape(-1, n_ops)[
            :nb, ops.UPSAT_OP : ops.UPSAT_OP + ops.nph
        ]
        product = np.concatenate([ups[cell - 1] * ups[cell], ups[cell] * ups[cell + 1]])
        width = RAMP * m.params.phase_existence_tolerance
        assert np.any((product > 0) & (product < width)), product

        rows, cols = np.asarray(e.jac_rows), np.asarray(e.jac_cols)
        blocks = {
            (r, c): b
            for r in (cell - 1, cell, cell + 1)
            for b in range(rows[r], rows[r + 1])
            for c in [cols[b]]
        }
        probed = list(blocks.values())
        # the ramp has to shape the probed blocks, or the check would only test the unweighted term
        assert np.abs(j1[probed] - j0[probed]).max() > 1e-2 * np.abs(j1[probed]).max()

        X = np.array(e.X, copy=False)
        worst = 0.0
        for v in range(nv):
            x0 = X[cell * nv + v]
            h = 1e-7 * max(1.0, abs(x0))
            X[cell * nv + v] = x0 + h
            rp, _ = assemble(RAMP)
            X[cell * nv + v] = x0 - h
            rm, _ = assemble(RAMP)
            X[cell * nv + v] = x0
            assert np.isfinite(rp).all() and np.isfinite(rm).all()
            fd = (rp - rm) / (2 * h)
            for r in (cell - 1, cell, cell + 1):
                analytic, numeric = (
                    j1[blocks[(r, cell)]][:, v],
                    fd[r * nv : (r + 1) * nv],
                )
                assert np.isfinite(analytic).all()
                scale = max(np.abs(analytic).max(), np.abs(numeric).max())
                if scale > 0:
                    worst = max(worst, np.abs(analytic - numeric).max() / scale)
        assert worst < 1e-6, worst
