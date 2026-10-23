"""kin_state of the PHREEQC and Reaktoro flashes on carbonated_water states at 50 C,
100 bar, and the calcite + quartz carbonated_water model (built, not run)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from darts.physics.properties.phreeqc import Flash as PhreeqcFlash

T_K, P_BAR = 323.15, 100.0
M_CO2 = 0.80  # mol CO2 per kg water: carbonated_water injection stream
MW_H2O = 18.016e-3
CAL = (['Solid_CaCO3'], ['Ca', 'C', 'O', 'H'])
CAL_QZ = (['Solid_CaCO3', 'Solid_SiO2'], ['Ca', 'Si', 'C', 'O', 'H'])
# dissolved Si at half the quartz solubility of phreeqc.dat at 50 C in acidic water
HALF_QZ = {'Ca': 0.02, 'C': 0.02, 'O': 0.06 + 2 * 1.13e-4, 'Si': 1.13e-4}
MODEL_DIR = Path(__file__).resolve().parents[1] / 'models/chemistry/carbonated_water'


def state(components, n_solid, extra=None):
    """[p, mineral entries (0), fluid element fractions but the last] for 1 kg water
    with M_CO2 mol CO2 and the ``extra`` moles of elements."""
    mol = dict.fromkeys(components, 0.0)
    mol['H'] += 2 / MW_H2O
    mol['O'] += 1 / MW_H2O + 2 * M_CO2
    mol['C'] += M_CO2
    for el, m in (extra or {}).items():
        mol[el] += m
    z = np.array([max(mol[el], 1e-9) for el in components])
    z /= z.sum()
    return np.concatenate([[P_BAR], np.zeros(n_solid), z[:-1]])


def flash(cls, minerals, components, db='phreeqc.dat'):
    return cls(
        min_z=1e-11,
        minerals=minerals,
        components=np.array(components),
        temperature=T_K,
        database_filename=db,
    )


# PHREEQC (phreeqc.dat) kin_state of the injection stream, without and with 0.02 mol
# CaCO3 dissolved
EXTRA = {'inject': None, 'calcite': {'Ca': 0.02, 'C': 0.02, 'O': 0.06}}
KIN_STATE = {
    'inject': {
        'SR_CaCO3': 2.8739000009285985e-11,
        'Act(H+)': 0.0006547959205180741,
        'Act(CO2)': 0.7564906153585023,
        'Act(H2O)': 0.9867535483218187,
        'Act(HCO3-)': 0.0006542239743661036,
        'Act(CO3-2)': 7.474898138977582e-11,
        'm(Na)': 0.0,
    },
    'calcite': {
        'SR_CaCO3': 0.4874590903019476,
        'Act(H+)': 1.4347729563465081e-05,
        'Act(CO2)': 0.7476546936708528,
        'Act(H2O)': 0.9861373161222945,
        'Act(HCO3-)': 0.02945446265897328,
        'Act(CO3-2)': 1.5326518827119886e-07,
        'm(Na)': 0.0,
    },
}


@pytest.mark.parametrize('case', list(KIN_STATE))
def test_phreeqc_kin_state(case):
    fl = flash(PhreeqcFlash, *CAL)
    out = fl.evaluate(state(CAL[1], 1, EXTRA[case]))
    assert out[4] == pytest.approx(KIN_STATE[case], rel=1e-6)
    assert out[6].shape == (len(fl.aqueous_species),)


def test_phreeqc_calcite_quartz_and_sodium():
    fl = flash(PhreeqcFlash, *CAL_QZ)
    out = fl.evaluate(state(CAL_QZ[1], 2, HALF_QZ))
    assert 0.3 < out[4]['SR_SiO2'] < 0.7 and 0 < out[4]['SR_CaCO3'] < 1
    assert fl.aqueous_species[-3:] == ['H4SiO4', 'H3SiO4-', 'H2SiO4-2']
    assert out[6].sum() == pytest.approx(1.0) and out[6][-3] > 0
    na = (['Solid_CaCO3'], ['Na', 'Cl', 'Ca', 'C', 'O', 'H'])  # 0.5 mol/kgw NaCl
    extra = {'Na': 0.5, 'Cl': 0.5, 'Ca': 0.02, 'C': 0.02, 'O': 0.06}
    ks = flash(PhreeqcFlash, *na).evaluate(state(na[1], 1, extra))[4]
    assert ks['m(Na)'] == pytest.approx(0.5, rel=2e-3)


def test_reaktoro_species_and_quartz():
    rkt = pytest.importorskip('reaktoro')
    from darts.physics.properties.reaktoro import Flash as ReaktoroFlash

    cal_dol = (['Solid_CaCO3', 'Solid_CaMg(CO3)2'], ['Ca', 'Mg', 'C', 'O', 'H'])
    for minerals, components in (CAL, cal_dol):
        for db in ('supcrtbl', 'phreeqc.dat'):
            fl = flash(ReaktoroFlash, minerals, components, db)
            aq = rkt.AqueousPhase(rkt.speciate(' '.join(components)))
            speciated = rkt.ChemicalSystem(fl.db, aq).species()
            assert fl.aqueous_species == [s.name() for s in speciated]
            assert fl.cache_token == ''
    fl = flash(ReaktoroFlash, *CAL_QZ, db='supcrtbl')
    assert 'SiO2(aq)' in fl.aqueous_species and 'H4SiO4(aq)' not in fl.aqueous_species
    assert fl.cache_token != ''
    ks = fl.evaluate(state(CAL_QZ[1], 2, HALF_QZ))[4]
    assert {'Act(HCO3-)', 'Act(CO3-2)', 'm(Na)', 'SR_SiO2', 'SR_CaCO3'} <= set(ks)
    assert ks['m(Na)'] == 0.0 and 0.0 < ks['SR_SiO2'] < 2.0
    assert math.isfinite(ks['Act(CO3-2)'])


@pytest.fixture
def model_class(monkeypatch, tmp_path):
    """carbonated_water Model class; model.py imports its sibling conversions.py."""
    monkeypatch.syspath_prepend(str(MODEL_DIR))
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location('cw_model', MODEL_DIR / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def test_carbonated_water_calcite_quartz_model(model_class):
    with pytest.raises(ValueError, match='needs a kinetics database with quartz'):
        model_class(nx=5, minerals=['calcite', 'quartz'])
    with pytest.raises(ValueError, match='roughness converts between'):
        # the default database (P&K) states no area basis
        model_class(nx=5, minerals=['calcite'], roughness=8.0)
    ho = dict(kinetic_database='HermanskaOelkers', kinetic_mechanisms=None)
    with pytest.warns(UserWarning, match='applied unconverted'):
        model_class(nx=5, minerals=['calcite'], **ho)
    m = model_class(nx=5, minerals=['calcite', 'quartz'], roughness=8.0, **ho)
    assert m.elements == ['Solid_CaCO3', 'Solid_SiO2', 'Ca', 'Si', 'C', 'O', 'H']
    rates = m.physics.property_containers[0].kinetic_rate_ev
    assert {name: [r.name for r in kr.mechanisms] for name, kr in rates.items()} == {
        'Solid_CaCO3': ['acidic', 'carbonate_inhibited'],
        'Solid_SiO2': ['acidic', 'basic'],
    }
    assert all(kr.area_factor == 8.0 for kr in rates.values())
    assert m.solid_sat[0] == pytest.approx([0.2 * 0.7, 0.8 * 0.7])
