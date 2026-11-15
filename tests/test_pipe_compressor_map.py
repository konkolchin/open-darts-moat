"""
Named compressor-data import and map validation.
"""

import numpy as np
import pytest

from darts.pipes.compressor_map import read_compressor_maps
from darts.pipes.equipment import GasCompressor

MAP = """COMPRESSORS
1
CMPR-1
3 2
1000
2000
0 1
3
PRESSURE RATIO TABLE 1
2 3
1.8 2.6
1 1.2
TEMPERATURE RATIO TABLE 1
1.1 1.3
1.05 1.2
1 1
REDUCED SURGE MASSFLOW TABLE 1
0.1 0.2
"""


@pytest.mark.parametrize('sequence', [list, tuple, np.asarray])
def test_map_constructor_accepts_sequences_and_arrays(sequence) -> None:
    compressor = GasCompressor(
        corrected_mass_rates=sequence([0, 1]),
        corrected_speeds=sequence([1000, 2000]),
        pressure_ratios=sequence([[2, 3], [1, 1]]),
        temperature_ratios=sequence([[1.1, 1.2], [1, 1]]),
        surge_mass_rates=sequence([0.1, 0.2]),
    )
    np.testing.assert_allclose(
        compressor.characteristic(0, 101300, 288, 1000), [2, 1.1]
    )


def test_import_preserves_identifier_axes_and_tables(tmp_path) -> None:
    path = tmp_path / 'compressor.cmp'
    path.write_text(MAP)
    maps = read_compressor_maps(path)
    assert list(maps) == ['CMPR-1']
    np.testing.assert_allclose(
        maps['CMPR-1'].characteristic(1, 101300, 288, 2000), [2.6, 1.2]
    )
    np.testing.assert_allclose(
        maps['CMPR-1'].characteristic(0.5, 101300, 288, 1500), [2.35, 1.1625]
    )


@pytest.mark.parametrize(
    'text',
    [
        MAP[:-8],
        MAP.replace('PRESSURE RATIO', 'HEAD'),
        MAP + 'extra',
        MAP.replace('3 2', '1 2'),
    ],
)
def test_malformed_map_is_rejected(tmp_path, text) -> None:
    path = tmp_path / 'compressor.cmp'
    path.write_text(text)
    with pytest.raises(ValueError):
        read_compressor_maps(path)


def test_multiple_maps_are_selected_by_identifier(tmp_path) -> None:
    block = MAP.split('CMPR-1', 1)[1]
    second = block.replace('TABLE 1', 'TABLE 2')
    path = tmp_path / 'compressor.cmp'
    path.write_text('COMPRESSORS\n2\nFIRST' + block + 'SECOND' + second)
    assert list(read_compressor_maps(path)) == ['FIRST', 'SECOND']


@pytest.mark.parametrize(
    'flows,speeds,pressure,temperature,surge',
    [
        ([0, 0], [1000, 2000], [[2, 2], [1, 1]], [[1.2, 1.2], [1, 1]], [0, 0]),
        ([0, 1], [1000, 1000], [[2, 2], [1, 1]], [[1.2, 1.2], [1, 1]], [0, 0]),
        ([0, 1], [1000, 2000], [[2, 2]], [[1.2, 1.2], [1, 1]], [0, 0]),
        ([0, 1], [1000, 2000], [[2, 2], [1, 1]], [[1.2], [1]], [0, 0]),
        ([0, 1], [1000, 2000], [[2, 2], [1, 1]], [[1.2, 1.2], [1, 1]], [0, 2]),
        (
            [0, 1],
            [1000, 2000],
            [[2, float('nan')], [1, 1]],
            [[1.2, 1.2], [1, 1]],
            [0, 0],
        ),
    ],
)
def test_invalid_map_dimensions_axes_and_values(
    flows, speeds, pressure, temperature, surge
) -> None:
    with pytest.raises(ValueError):
        GasCompressor(flows, speeds, pressure, temperature, surge)
