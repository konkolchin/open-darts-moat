"""1D fault-profile figure (slip, Coulomb stress, friction coefficient, + shear/normal/pressure) for
one case. Thin wrapper: all plotting/formatting is done by main.plot_profiles (no duplicated code),
this only picks the case folder and which fault step(s) to plot.
"""
import os
import sys
from main import plot_profiles, read_pvd

# result folder: first command-line argument, e.g. `python plot_fault_1d.py <folder>`
data_folder = sys.argv[1] if len(sys.argv) > 1 else 'sol_mixed_well_slip_weakening_new_setup_coarse_longerfault.geo'

# fault step(s) to plot. None -> last available (post-slip). Set a list to overlay, e.g. [1, 500, 1010].
fault_steps = None


def main():
    steps = fault_steps
    _, files = read_pvd(os.path.join(data_folder, 'solution_fault.pvd'))
    last_step = int(files[-1].replace('solution_fault', '').replace('.vtu', ''))
    if steps is None:
        steps = [last_step]

    plot_profiles(data_folder=data_folder, labels=['step %d' % s for s in steps],
                  analytics=None, animate=False, fault_steps=steps, signed_slip=True)
    print('wrote', os.path.join(data_folder, 'fault_plot.png'), 'for steps', steps)


if __name__ == '__main__':
    main()
