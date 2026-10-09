"""1D fault-profile figure (slip, Coulomb stress, friction coefficient, + shear/normal/pressure) for
one case. Thin wrapper: all plotting/formatting is done by main.plot_profiles (no duplicated code),
this only picks the case folder and which fault step(s) to plot.
"""
import os
from main import plot_profiles, read_pvd

data_folder = 'sol_mixed_well_slip_weakening_new_setup_coarse_longerfault.geo'

# fault step(s) to plot. None -> last available (post-slip). Set a list to overlay, e.g. [1, 500, 1010].
fault_steps = None

_, files = read_pvd(os.path.join(data_folder, 'solution_fault.pvd'))
last_step = int(files[-1].replace('solution_fault', '').replace('.vtu', ''))
if fault_steps is None:
    fault_steps = [last_step]

plot_profiles(data_folder=data_folder, labels=['step %d' % s for s in fault_steps],
              analytics=None, animate=False, fault_steps=fault_steps, signed_slip=True)
print('wrote', os.path.join(data_folder, 'fault_plot.png'), 'for steps', fault_steps)
