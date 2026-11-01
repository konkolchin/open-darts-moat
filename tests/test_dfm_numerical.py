"""
Numerical differentiation of the DFM velocities (``diff_method='numerical'``) on the
vertical model of ``models/dfm_well``, with 'OBL' properties so that the derivatives
can be compared with those of the OBL operators.
"""

import numpy as np
import pytest

pytest.importorskip("darts.engines")

DT = 1e-4 / 86400  # day, the first timestep of the model


def test_numerical_derivatives_leave_the_state_and_match_obl(dfm_model):
    m = dfm_model(diff_method="numerical", prop_eval_method="OBL", backend="legacy")
    e, nv = m.physics.engine, m.physics.n_vars
    w = m.reservoir.wells[0]
    pipe = m.wells[w.name]
    a, b = w.well_head_idx * nv, (w.well_head_idx + w.num_segments) * nv
    x = np.asarray(e.X)[a:b]
    # in-place += eps; -= eps would move x, so the engine.X check below can fail
    assert np.any(x[1::nv] + pipe.eps_z - pipe.eps_z != x[1::nv])
    before = np.array(e.X)
    assert m.assemble_dfm_linear_system(DT, e.t, 0) == 0
    assert np.array_equal(np.asarray(e.X).view(np.uint64), before.view(np.uint64))

    assert m.run_timestep(DT, e.t)
    numerical = np.array(w.phases_vels_ders).reshape(m.physics.nph, -1, 2 * nv)
    pipe.diff_method = "OBL"
    vel, der = pipe.evaluate(x)
    assert np.array_equal(vel, np.asarray(w.phases_vels))
    der = der.reshape(numerical.shape)
    scale = np.abs(der).max(axis=2)
    error = np.abs(numerical - der).max(axis=2) / np.where(scale > 0, scale, 1)
    assert error.max() < 1e-4
