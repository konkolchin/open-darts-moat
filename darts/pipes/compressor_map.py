"""
Read rectangular compressor maps in the OLGA compressor-data format.
"""

from pathlib import Path

from darts.pipes.equipment import GasCompressor


def read_compressor_maps(path: str | Path) -> dict[str, GasCompressor]:
    """
    Load named maps with corrected mass flow [kg/s] and corrected speed [rpm].

    Axes and table rows may wrap across lines. Reference conditions are 288 K
    and 101300 Pa absolute. The file supplies pressure/temperature ratios and
    corrected surge mass flow; compressor dynamics and recycle are not included.

    :param path: Compressor-data text file.
    :return: Maps keyed by the compressor identifiers selected by COMPRDATA.
    """
    tokens = iter(Path(path).read_text(encoding='utf-8-sig').split())

    def take() -> str:
        return next(tokens)

    def numbers(count: int) -> list[float]:
        return [float(take().replace('D', 'E').replace('d', 'e')) for _ in range(count)]

    def heading(words: tuple[str, ...], index: int) -> None:
        if tuple([take() for _ in words]) != words or take() != str(index):
            raise ValueError('Unexpected compressor table heading')

    maps = {}
    try:
        if take() != 'COMPRESSORS':
            raise ValueError('Expected COMPRESSORS file identification')
        count = int(take())
        if count < 1:
            raise ValueError('Compressor file must contain at least one map')
        for index in range(1, count + 1):
            label = take()
            if label in maps:
                raise ValueError(f'Duplicate compressor identifier: {label}')
            n_flow, n_speed = int(take()), int(take())
            if n_flow < 2 or n_speed < 2:
                raise ValueError(
                    'Compressor maps need at least two flow and speed points'
                )
            speeds, flows = numbers(n_speed), numbers(n_flow)
            heading(('PRESSURE', 'RATIO', 'TABLE'), index)
            pressure = [numbers(n_speed) for _ in range(n_flow)]
            heading(('TEMPERATURE', 'RATIO', 'TABLE'), index)
            temperature = [numbers(n_speed) for _ in range(n_flow)]
            heading(('REDUCED', 'SURGE', 'MASSFLOW', 'TABLE'), index)
            maps[label] = GasCompressor(
                flows, speeds, pressure, temperature, numbers(n_speed)
            )
        if next(tokens, None) is not None:
            raise ValueError('Unexpected trailing compressor-data entries')
    except StopIteration as error:
        raise ValueError('Incomplete compressor-data file') from error
    return maps
