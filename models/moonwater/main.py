"""Runs the moonwater model as a closed crucible and with the open far field for 28 days and saves both runs for
plotting.py.

Each run writes output_<config>/ (open-darts output, run log) and output_<config>/figures/frames.npz, the state of every
cell and the extraction performance at each report; moonwater.png puts both runs side by side at 28 days. With animate
set, main.py also draws each run: a frame_NNN.png per report and animation.mp4 with the r-z maps, the extraction
performance and every cell on the P-T and P-h diagrams. `python plotting.py output_closed/figures` draws a saved run
without running the model.
"""
import numpy as np
import plotting
from model import Model

from darts.engines import redirect_darts_output

animate = False  # draw the frames and the video of each run: slower than the runs, off for CI
reports = np.r_[1 / 24, 0.25, 0.5, np.arange(1.0, 29.0)]  # days


def main():
    folders = []
    for config in ('closed', 'open'):
        redirect_darts_output(f'run_{config}.log')
        m = Model(config)
        m.init()
        m.set_output(output_folder=f'output_{config}')
        frames = [plotting.frame(m)]
        for t in reports:
            m.run(days=t - m.physics.engine.t)
            frames.append(plotting.frame(m))
        m.print_timers()
        water = m.produced * plotting.KG
        print(f'{config}: produced {water:.2f} kg, lost to the far field {m.lost * plotting.KG:.2f} kg, '
              f'heater {m.heat / 1e3:.0f} MJ, {m.heat / 1e3 / water:.1f} MJ per kg produced')
        folders.append(f'output_{config}/figures')
        plotting.save(m, folders[-1], frames)
        if animate:
            plotting.render(folders[-1])
    plotting.summary(folders, 'moonwater.png')


if __name__ == '__main__':
    main()
