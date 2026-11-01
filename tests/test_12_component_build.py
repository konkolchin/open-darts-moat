"""Keep the integration branch usable for twelve-component CPU models."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


def _constant_k_model():
    """
    Load the existing constant-K regression model without changing sys.path.
    """
    path = Path(__file__).resolve().parents[1] / "models/2ph_constant_k/model.py"
    spec = spec_from_file_location("constant_k_12_component_model", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    physics_base = module.PhysicsBase

    class UniformCompositionGrid(physics_base):
        def __init__(self, components, phases, timer, **kwargs):
            # Extrapolation needs one simplex spacing; the example otherwise
            # derives a different spacing from each component's upper bound.
            steps = kwargs["axes_step"]
            kwargs["axes_step"] = [steps[0]] + [1e-5] * (len(components) - 1)
            super().__init__(components, phases, timer, **kwargs)

    module.PhysicsBase = UniformCompositionGrid

    class TwelveComponentModel(module.Model):
        def set_well_controls(self):
            from darts.engines import well_control_iface

            self.physics.set_well_controls(
                wctrl=self.reservoir.get_well("I1").control,
                control_type=well_control_iface.MOLAR_RATE,
                is_inj=True,
                target=1.0,
                phase_name="gas",
                inj_composition=self.inj_composition,
            )
            self.physics.set_well_controls(
                wctrl=self.reservoir.get_well("P1").control,
                control_type=well_control_iface.BHP,
                is_inj=False,
                target=50.0,
            )

    return TwelveComponentModel


@pytest.mark.parametrize("algorithm", ["linear", "multilinear"])
def test_twelve_component_simulation(algorithm, tmp_path):
    """
    Advance a twelve-component model through the compiled engine and interpolator.
    """
    model_class = _constant_k_model()
    components = ["CO2"] + [f"C{i}" for i in range(1, 12)]
    model = model_class(
        obl_points=20,
        reservoir_type="1D",
        nx=4,
        components=components,
        itor_type=algorithm,
    )
    model.init(platform="cpu", itor_type=algorithm, verbose=False)
    model.set_output(output_folder=str(tmp_path / algorithm), verbose=False)
    model.run(0.001, verbose=False)

    assert model.physics.nc == 12
    assert model.physics.n_vars == 12
    assert model.physics.engine.t == pytest.approx(0.001)
    state = np.asarray(model.physics.engine.X)
    assert np.isfinite(state).all()
    compositions = state.reshape(-1, 12)[:, 1:]
    assert compositions.min() >= -1e-8
    assert compositions.sum(axis=1).max() <= 1.0 + 1e-8
    assert type(model.physics.acc_flux_itor[0]).__name__.startswith(algorithm + "_")
