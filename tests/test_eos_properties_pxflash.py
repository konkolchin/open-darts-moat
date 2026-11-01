import numpy as np
import pytest
from dartsflash.components import CompData
from dartsflash.libflash import EoS, FlashResults, PXFlashResults
from dartsflash.mixtures import DARTSFlash, Mixture

from darts.physics.properties.eos_properties import (
    EoSDensity,
    EoSEnthalpy,
    EoSFugacity,
)


@pytest.mark.parametrize("evaluate_pt", [True, False], ids=["PT", "PH"])
@pytest.mark.parametrize("evaluator", [EoSDensity, EoSEnthalpy, EoSFugacity])
def test_pxflash_properties_match_direct_eos(evaluator, evaluate_pt):
    """
    Preserve phase-property values through PT initialization and PH evaluation.
    """
    pressure, temperature, composition = 10.0, 350.0, [1.0]
    mixture = Mixture(CompData(["CO2"], setprops=True))
    mixture.set_vl_eos(vl_eos_name="PR", root_order=[EoS.MAX])
    mixture.init_flash(
        flash_type=DARTSFlash.FlashType.PHFlash, t_min=250.0, t_max=600.0
    )
    eos = mixture.eos["PR"]
    enthalpy = EoSEnthalpy(eos=eos, root_flag=EoS.MAX).evaluate(
        pressure, temperature, composition
    )
    assert (
        mixture.evaluate(
            pressure,
            temperature if evaluate_pt else enthalpy,
            composition,
            evaluate_PT=evaluate_pt,
        )
        == 0
    )
    results = mixture.get_flash_results(evaluate_PT=evaluate_pt)
    assert type(results) is (FlashResults if evaluate_pt else PXFlashResults)

    property_ev = evaluator(flash_ev=mixture, phase_idx=0)
    property_ev.evaluate_PT_bool = evaluate_pt
    actual = property_ev.evaluate(pressure, temperature, composition)
    expected = evaluator(eos=eos, root_flag=EoS.MAX).evaluate(
        pressure, temperature, composition
    )
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
