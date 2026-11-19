"""
Plot initial and final pipe profiles and accepted-step time series as PDFs.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend('Agg')


def plot_results(output: Path):
    """
    Read saved results and write the profile and time-series figures.

    :param output: Directory containing profiles.npz and trends.csv.
    """
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    with np.load(output / 'profiles.npz') as profiles:
        figure, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        for axis, field, label in zip(axes, ['pressure_bar', 'temperature_C'], ['Pressure [bar]', 'Temperature [°C]'], strict=True):
            axis.plot(profiles['distance_m'], profiles[field][0], color='black', label='Initial conditions')
            axis.plot(profiles['distance_m'], profiles[field][-1], '--', color='tab:blue', label=f"DARTS-well, {profiles['time_s'][-1]:g} s")
            axis.axvline(1000., color='gray', linewidth=.7)
            axis.set(xlabel='Distance from inlet [m]', ylabel=label)
            axis.grid(alpha=.2)
            axis.legend()
        figure.savefig(output / 'profile_comparison.pdf')
        plt.close(figure)

    data = np.atleast_1d(np.genfromtxt(output / 'trends.csv', delimiter=',', names=True))
    quantities = [
        ('inlet_rate_m3_s', 'Gas volume rate at 0 m [m³/s]'),
        ('outlet_rate_m3_s', 'Gas volume rate at 1990 m [m³/s]'),
        ('inlet_pressure_bar', 'Pressure at 5 m [bar]'),
        ('outlet_pressure_bar', 'Pressure at 1995 m [bar]'),
        ('inlet_temperature_C', 'Temperature at 5 m [°C]'),
        ('outlet_temperature_C', 'Temperature at 1995 m [°C]'),
        ('compressor_mass_rate_kg_s', 'Compressor mass rate [kg/s]'),
        ('compressor_surge_rate_m3_s', 'Secured surge volume flow [m³/s]'),
        ('compressor_power_W', 'Compressor fluid power [W]'),
        ('compressor_speed_rpm', 'Compressor speed [rpm]'),
        ('compressor_pressure_ratio', 'Mapped pressure ratio [−]'),
        ('adjacent_cell_pressure_ratio', 'Adjacent-cell pressure ratio [−]'),
    ]
    figure, axes = plt.subplots(6, 2, figsize=(10, 16), constrained_layout=True)
    for axis, (field, label) in zip(axes.flat, quantities, strict=True):
        axis.plot(data['time_s'], data[field], '--', color='tab:blue', linewidth=1.3, label='DARTS-well')
        axis.set(xlabel='Time [s]', ylabel=label, xscale='log', xlim=(data['time_s'][0], data['time_s'][-1]))
        axis.grid(alpha=.2)
        axis.legend()
    figure.savefig(output / 'trend_comparison.pdf')
    plt.close(figure)


if __name__ == '__main__':
    plot_results(Path(__file__).resolve().parent / 'results')
