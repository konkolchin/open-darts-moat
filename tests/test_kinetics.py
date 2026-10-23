"""Mineral rate laws of darts.physics.properties.kinetics.

Expected values are written out from the published equations and tables,
independently of the implementation:
  Hermanska et al. (2022) Chem. Geol. 597, 120807, Table 2 (quartz)
  Oelkers & Addassi (2025) Chem. Geol. 673, 122528, Table 1, Eqs. 4, 6, 8 (carbonates)
  Rimstidt (2015) Geochim. Cosmochim. Acta 167, 195-204, Eqs. 5, 7, 11 (Na, quartz)
The default database (Palandri & Kharaka) is checked against stored rates.
"""

import json
import math

import pytest

from darts.physics.properties.kinetics import (
    _DEFAULT_DB_DIR,
    KineticRate,
    LinearReactionSurfaceArea,
    ReactionMechanism,
)

R = 8.314  # gas constant of the three papers
BET = LinearReactionSurfaceArea(1.0, area_basis='BET')
GEO = LinearReactionSurfaceArea(0.925, area_basis='geometric')


def rate(db, mineral, mechanisms=None, area=None, roughness=None):
    """Rate law on a unit surface area of the database's basis, or on ``area``."""
    if area is None:
        area = BET if db == 'HermanskaOelkers' else LinearReactionSurfaceArea(1.0)
    return KineticRate(
        1e-11, mineral, mechanisms, area, kinetic_database=db, roughness=roughness
    )


@pytest.mark.parametrize(
    'formula, mech, logk25, tol',
    [  # printed log k25 of the tables; tolerance: half a unit of the last printed
        # digit, or the deviation of the printed A and Ea where that is larger
        ('SiO2', 'acidic', -11.4, 0.05),
        ('SiO2', 'basic', -15.0, 0.05),
        ('CaCO3', 'acidic', -2.05, 0.005),
        ('CaCO3', 'carbonate_inhibited', -6.61, 0.005),
        ('CaMg(CO3)2', 'acidic', -4.67, 0.005),
        ('CaMg(CO3)2', 'carbonate_inhibited', -8.57, 0.006),
        ('MgCO3', 'acidic', -6.10, 0.005),
        ('MgCO3', 'carbonate_inhibited', -9.45, 0.005),
        ('FeCO3', 'acidic', -5.50, 0.005),
        ('FeCO3', 'carbonate_inhibited', -9.10, 0.01),
    ],
)
def test_database_reproduces_the_printed_log_k25(formula, mech, logk25, tol):
    k25 = rate('HermanskaOelkers', formula, [mech]).mechanisms[0].k
    assert abs(math.log10(k25) - logk25) <= tol


def test_quartz_hermanska_by_hand():
    T, aH, sr = 323.15, 10**-4.961, 0.3
    expected = (
        4.03e-4 * math.exp(-45600 / (R * T)) * aH**0.3
        + 0.105 * math.exp(-80000 / (R * T)) * aH**-0.4
    ) * (1 - sr)
    got = rate('HermanskaOelkers', 'SiO2').surface_rate(
        {'Act(H+)': aH, 'SR_SiO2': sr}, T
    )
    assert got == pytest.approx(expected, rel=1e-12)
    assert math.log10(expected / (1 - sr)) == pytest.approx(-11.76, abs=0.005)


def test_calcite_and_dolomite_oelkers_by_hand():
    T, aH, a_hco3, a_co3 = 323.15, 10**-4.23, 7.26e-3, 9.22e-9
    ks = {
        'Act(H+)': aH,
        'Act(HCO3-)': a_hco3,
        'Act(CO3-2)': a_co3,
        'SR_CaCO3': 0.01,
        'SR_CaMg(CO3)2': 0.5,
    }
    S = a_hco3 + a_co3
    cal = (
        5.625 * math.exp(-16000 / (R * T)) * aH
        + 62.5 * math.exp(-48000 / (R * T)) * (1 - 160 * S / (1 + 160 * S))
    ) * (1 - 0.01)
    dol = (
        1.2e-3 * math.exp(-10000 / (R * T)) * aH**0.5
        + 650 * math.exp(-65000 / (R * T)) * (1 - 5000 * S / (1 + 5000 * S))
    ) * (1 - 0.5 ** (1 / 1.9))
    got = [
        rate('HermanskaOelkers', f).surface_rate(ks, T) for f in ('CaCO3', 'CaMg(CO3)2')
    ]
    assert got == pytest.approx([cal, dol], rel=1e-12)


def test_carbonate_inhibition_halves_the_rate_at_one_over_kc():
    kr = rate('HermanskaOelkers', 'CaCO3', ['carbonate_inhibited'])
    ks = {'Act(HCO3-)': 0.0, 'Act(CO3-2)': 0.0, 'SR_CaCO3': 0.0}
    free = kr.surface_rate(ks, 298.15)
    half = kr.surface_rate(dict(ks, **{'Act(HCO3-)': 1 / 160}), 298.15)
    assert free == pytest.approx(10**-6.614, rel=1e-3)
    assert half == pytest.approx(free / 2, rel=1e-14)


def test_rimstidt_equation_11_and_regression_form():
    def eq11(T, aH, m):  # 10^(-(E/2.303R)(1/T)) as printed
        return (
            0.646 * 10 ** (-(74800 / (2.303 * R)) / T)
            + 6.64 * 10 ** (-(88000 / (2.303 * R)) / T) * m**0.331 / aH**0.441
        )

    kr = rate('Rimstidt2015', 'SiO2')
    for T, pH, m in ((298.15, 8.2, 0.46), (323.15, 4.96, 1.0), (373.15, 6.0, 0.5)):
        got = kr.surface_rate({'Act(H+)': 10**-pH, 'm(Na)': m, 'SR_SiO2': 0.0}, T)
        assert math.log10(got / eq11(T, 10**-pH, m)) == pytest.approx(0, abs=0.005)
        reg = 10 ** (-0.190 - 3907 / T) + 10 ** (
            0.822 - 4596 / T + 0.441 * pH + 0.331 * math.log10(m)
        )
        assert math.log10(got / reg) == pytest.approx(0, abs=0.005)
    # 25 C seawater (pH 8.2, 0.46 m Na) against pure water: 161x by Eq. 11
    sea = kr.surface_rate({'Act(H+)': 10**-8.2, 'm(Na)': 0.46, 'SR_SiO2': 0.0}, 298.15)
    pure = kr.surface_rate({'Act(H+)': 10**-8.2, 'm(Na)': 0.0, 'SR_SiO2': 0.0}, 298.15)
    assert sea / pure == pytest.approx(161, abs=1)


# Palandri & Kharaka surface rates [mol/m2/s] of all mechanisms at
# (T [K], a(H+), a(CO2), SR); the last SR lies above the cap of the affinity term
PK_STATES = [
    (298.15, 1e-3, 1e-3, 0.0),
    (323.15, 10**-5.5, 0.5, 0.5),
    (373.15, 1e-8, 2.0, 3.0),
    (348.15, 1e-6, 0.05, 250.0),
]
PK_RATES = {
    'CaCO3': [
        0.0005030671813676672,
        0.0002527353530033456,
        -0.023386101027036647,
        -0.01345595127414197,
    ],
    'CaMg(CO3)2': [
        2.0692362430530463e-05,
        9.976847867803877e-06,
        -0.00037539287211979007,
        -0.0018679785148817876,
    ],
    'MgCO3': [
        6.899553433828791e-09,
        1.069344476275235e-05,
        -0.003920885720414168,
        -0.001134355506336723,
    ],
}


@pytest.mark.parametrize('formula', list(PK_RATES))
def test_palandri_kharaka_stored_rates(formula):
    area = LinearReactionSurfaceArea(0.925)
    kr = KineticRate(1e-11, formula, ['acidic', 'neutral', 'carbonate'], area)
    for (T, aH, aCO2, sr), r in zip(PK_STATES, PK_RATES[formula], strict=True):
        ks = {'Act(H+)': aH, 'Act(CO2)': aCO2, 'SR_' + formula: sr}
        assert kr.surface_rate(ks, T) == pytest.approx(r, rel=1e-13)
        # [kmol/d/m3]: area [m2/mol] x molar density [mol/m3] x rate [mol/m2/s]
        per_volume = -0.925 * 0.3 * 27.0e3 * r * 86.4
        assert kr.evaluate(ks, 0.3, 27.0, T) == pytest.approx(per_volume, rel=1e-13)


def test_area_basis_conversion_and_roughness_checks():
    ks = {'Act(H+)': 1e-5, 'SR_SiO2': 0.0}
    bet = rate('HermanskaOelkers', 'SiO2').surface_rate(ks, 323.15)
    geo = rate('HermanskaOelkers', 'SiO2', area=GEO, roughness=8.0)
    assert geo.area_factor == 8.0
    assert geo.surface_rate(ks, 323.15) == pytest.approx(8 * bet, rel=1e-14)
    assert KineticRate._area_factor('geometric', 'BET', 4.0) == 0.25
    for roughness in (None, 0.0, -8.0, float('nan')):  # a conversion needs it > 0
        with pytest.raises(ValueError, match='need the roughness'):
            rate('HermanskaOelkers', 'SiO2', area=GEO, roughness=roughness)
    unused = [  # no conversion: a basis not stated, or both the same
        ('PalandriKharaka', 'CaCO3', GEO),
        ('Rimstidt2015', 'SiO2', GEO),
        ('HermanskaOelkers', 'SiO2', BET),
        ('HermanskaOelkers', 'SiO2', LinearReactionSurfaceArea(1.0)),
    ]
    for db, mineral, area in unused:
        with pytest.raises(ValueError, match='roughness converts between'):
            rate(db, mineral, area=area, roughness=8.0)
    with pytest.warns(UserWarning, match='rates per BET area are applied unconverted'):
        rate('HermanskaOelkers', 'SiO2', area=LinearReactionSurfaceArea(1.0))
    misspelt = LinearReactionSurfaceArea(1.0, area_basis='Geometric')
    with pytest.raises(ValueError, match="'BET' or 'geometric': 'Geometric'"):
        rate('HermanskaOelkers', 'SiO2', area=misspelt)
    with pytest.raises(ValueError, match="'bet'"):  # unknown database basis
        KineticRate._area_factor('bet', None, None)


def test_schema_errors_and_defaults():
    assert [m.name for m in rate('HermanskaOelkers', 'SiO2').mechanisms] == [
        'acidic',
        'basic',
    ]
    with pytest.raises(ValueError, match='Unsupported mineral'):
        rate('HermanskaOelkers', '_meta')
    with pytest.raises(ValueError, match=r"Available: \['acidic', 'basic'\]$"):
        rate('HermanskaOelkers', 'SiO2', ['neutral'])
    with pytest.raises(KeyError, match=r'Act\(HCO3-\)'):
        rate('HermanskaOelkers', 'CaCO3').surface_rate(
            {'Act(H+)': 1e-5, 'SR_CaCO3': 0.1}, 300.0
        )
    tokens = {
        rate('HermanskaOelkers', 'SiO2').cache_token,
        rate('Rimstidt2015', 'SiO2').cache_token,
        rate('HermanskaOelkers', 'SiO2', area=GEO, roughness=4.0).cache_token,
    }
    assert len(tokens) == 3 and '' not in tokens


def test_cache_token_identifies_the_law(tmp_path):
    shipped = _DEFAULT_DB_DIR / 'PalandriKharaka.json'

    def copy(folder, **acidic):
        """The shipped database at another path, with calcite 'acidic' edited."""
        data = json.loads(shipped.read_text())
        data['CaCO3']['acidic'].update(acidic)
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'PalandriKharaka.json').write_text(json.dumps(data))
        return tmp_path / folder / 'PalandriKharaka.json'

    full = ['acidic', 'neutral', 'carbonate']
    assert rate('PalandriKharaka', 'CaCO3').cache_token == ''
    assert rate(str(shipped), 'CaCO3', full).cache_token == ''
    tokens = [
        rate(db, 'CaCO3', mechs).cache_token
        for db, mechs in (
            ('PalandriKharaka', ['acidic', 'neutral']),
            (copy('same'), None),
            (copy('k', logk=0.0), None),
            (copy('t_ref', T_ref_K=323.15), None),  # differs from 'same' only in T_ref
        )
    ]
    assert '' not in tokens and len(set(tokens)) == len(tokens)
    # the token is read when the cache is named, after any change to the mechanisms
    default, other = rate('PalandriKharaka', 'CaCO3'), rate('Rimstidt2015', 'SiO2')
    before = other.cache_token
    for kr in (default, other):
        kr.mechanisms[0].k *= 2
    assert default.cache_token != '' and other.cache_token != before


def test_mechanism_options_are_keyword_only():
    # a positional reaction order must not be taken for p
    with pytest.raises(TypeError):
        ReactionMechanism('acidic', 298.15, 1e-3, 14400, 1.0)
    assert ReactionMechanism('acidic', 298.15, 1e-3, 14400, p=0.5).p == 0.5
