"""A region that shares the FlashOperators of another region (``add_property_region(flash_region=...)``) also shares
its flash objects in ``EoSPhysics.set_mixture()``."""

import pytest
from dartsflash.components import CompData
from dartsflash.libflash import EoS
from dartsflash.mixtures import Mixture

from darts.models.darts_model import DartsModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.eos_physics import EoSPhysics


def make_physics(state_spec):
    comp_data = CompData(["C1", "nC4"], setprops=True)
    physics = EoSPhysics(
        ["C1", "nC4"],
        ["V", "L"],
        DartsModel().timer,
        [1.0, 0.01] + ([10.0] if state_spec > PhysicsBase.StateSpecification.P else []),
        state_spec=state_spec,
    )
    mixture = Mixture(comp_data)
    mixture.set_vl_eos("PR", root_order=[EoS.MAX, EoS.MIN])
    return physics, mixture, comp_data


def container(comp_data):
    return PropertyContainer(
        phases_name=["V", "L"],
        components_name=["C1", "nC4"],
        Mw=comp_data.Mw,
        temperature=300.0,
    )


@pytest.mark.parametrize(
    "state_spec", [PhysicsBase.StateSpecification.PT, PhysicsBase.StateSpecification.PH]
)
def test_sharing_region_reuses_flash_objects(state_spec):
    physics, mixture, comp_data = make_physics(state_spec)
    pc0, pc1 = container(comp_data), container(comp_data)
    physics.add_property_region(pc0, region=0)
    physics.add_property_region(pc1, region=1, flash_region=0)

    physics.set_mixture(mixture, region=0)
    physics.set_mixture(mixture, region=1)

    assert physics.flash_evs[1] is physics.flash_evs[0]
    assert pc1.flash_ev is pc0.flash_ev


def test_sharing_region_requires_target_set_first():
    physics, mixture, comp_data = make_physics(PhysicsBase.StateSpecification.PT)
    physics.add_property_region(container(comp_data), region=0)
    physics.add_property_region(container(comp_data), region=1, flash_region=0)
    with pytest.raises(AssertionError, match="call set_mixture"):
        physics.set_mixture(mixture, region=1)


def operators_physics(state_spec):
    """A shared-flash EoSPhysics with one region, its operators built."""
    from darts.physics.properties.basic import ConstFunc

    physics, mixture, comp_data = make_physics(state_spec)
    pc = container(comp_data)
    pc.temperature = 300.0 if state_spec <= PhysicsBase.StateSpecification.PT else None
    pc.density_ev = {ph: ConstFunc(500.0) for ph in pc.phases_name}
    pc.enthalpy_ev = {ph: ConstFunc(1.0) for ph in pc.phases_name}
    pc.conductivity_ev = {ph: ConstFunc(1.0) for ph in pc.phases_name}
    pc.viscosity_ev = {ph: ConstFunc(1.0) for ph in pc.phases_name}
    pc.rel_perm_ev = {ph: ConstFunc(1.0) for ph in pc.phases_name}
    physics.add_property_region(pc, region=0)
    physics.set_mixture(mixture, region=0)
    physics.set_operators()
    return physics


def test_ph_flash_operators_per_flash_key():
    PT, PH = PhysicsBase.StateSpecification.PT, PhysicsBase.StateSpecification.PH
    physics = operators_physics(PH)
    flash_operators = physics.flash_operators[0]
    assert set(flash_operators) == {PT, PH}
    assert (
        flash_operators[PT].state_spec == PT and flash_operators[PH].state_spec is None
    )
    assert flash_operators[PT].flash_key == PT and flash_operators[PH].flash_key == PH
    # the reservoir and output operators share the native flash, the thermal variable the PT flash
    assert physics.reservoir_operators[0].flash is flash_operators[PH]
    assert physics.property_operators[0].flash is flash_operators[PH]
    assert physics.thermal_var_operator.flash is flash_operators[PT]
    assert physics.get_flash_operators(0) is flash_operators[PH]
    assert physics.get_flash_operators(0, PT) is flash_operators[PT]


def test_pt_flash_operators_have_the_native_flash_only():
    PT = PhysicsBase.StateSpecification.PT
    physics = operators_physics(PT)
    assert list(physics.flash_operators[0]) == [PT]
    assert physics.thermal_var_operator.flash is physics.flash_operators[0][PT]


def test_operators_state_spec_must_match_shared_flash():
    PT, PH = PhysicsBase.StateSpecification.PT, PhysicsBase.StateSpecification.PH
    from darts.physics.base.operator_evaluator import PropertyOperators

    physics = operators_physics(PH)
    pc = physics.property_containers[0]
    flash_operators = physics.flash_operators[0]
    PropertyOperators(
        pc, True, state_spec=PT, flash_operators=flash_operators[PT], dz=0.01
    )
    with pytest.raises(AssertionError, match="does not match"):
        PropertyOperators(
            pc, True, state_spec=PT, flash_operators=flash_operators[PH], dz=0.01
        )


class LegacyContainer(PropertyContainer):
    """Overrides evaluate() monolithically instead of evaluate_flash()/evaluate_properties()."""

    def evaluate(self, state):
        super().evaluate(state)


def test_legacy_container_can_not_share_flash_operators():
    from darts.physics.properties.basic import ConstFunc

    PT = PhysicsBase.StateSpecification.PT
    for share in (True, False):
        physics, mixture, comp_data = make_physics(PT)
        physics.share_flash_operators = share
        pc = LegacyContainer(
            phases_name=["V", "L"],
            components_name=["C1", "nC4"],
            Mw=comp_data.Mw,
            temperature=300.0,
        )
        for name in ("density", "viscosity", "rel_perm"):
            setattr(pc, name + "_ev", {ph: ConstFunc(1.0) for ph in pc.phases_name})
        physics.add_property_region(pc, region=0)
        physics.set_mixture(mixture, region=0)
        if share:
            with pytest.raises(AssertionError, match="can not share flash results"):
                physics.set_operators()
        else:
            with pytest.warns(DeprecationWarning, match="overrides evaluate"):
                physics.set_operators()
            assert physics.flash_operators[0] is None


def test_mixture_none_is_rejected_for_a_sharing_region():
    physics, mixture, comp_data = make_physics(PhysicsBase.StateSpecification.PT)
    physics.add_property_region(container(comp_data), region=0)
    physics.add_property_region(container(comp_data), region=1, flash_region=0)
    physics.set_mixture(mixture, region=0)
    with pytest.raises(AssertionError, match="same mixture object"):
        physics.set_mixture(None, region=1)


def test_sharing_region_requires_the_same_mixture_object():
    physics, mixture, comp_data = make_physics(PhysicsBase.StateSpecification.PT)
    other = make_physics(PhysicsBase.StateSpecification.PT)[1]
    physics.add_property_region(container(comp_data), region=0)
    physics.add_property_region(container(comp_data), region=1, flash_region=0)
    physics.set_mixture(mixture, region=0)
    with pytest.raises(AssertionError, match="same mixture object"):
        physics.set_mixture(other, region=1)
