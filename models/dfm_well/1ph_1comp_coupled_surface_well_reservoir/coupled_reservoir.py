"""
One aquifer and independent radial surrounding grids in one engine mesh.
"""

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from darts.engines import conn_mesh, index_vector, value_vector
from darts.reservoirs.reservoir_base import ReservoirBase


class CoupledReservoir(ReservoirBase):
    """
    Merge disjoint reservoir grids; well connections supply their coupling.

    Aquifer block IDs precede the surrounding grid blocks, so aquifer well-index geometry
    can be evaluated by its original structured discretizer.
    """

    def __init__(self, timer, aquifer, surrounding_grids):
        super().__init__(timer)
        self.aquifer = aquifer
        self.parts = {'aquifer': aquifer, **surrounding_grids}
        self.slices = {}
        aquifer.wells = self.wells
        self.grav_acceleration_for_spe = 9.80665

    def discretize(self, verbose=False):
        cell_m, cell_p, tran, tran_d = [], [], [], []
        properties = {name: [] for name in ['volume', 'poro', 'depth', 'rock_cond', 'heat_capacity', 'op_num']}
        centers = []
        offset = 0
        for name, part in self.parts.items():
            horizontal_envelope = (name != 'aquifer' and np.ptp(part.segment_centers[:, 2]) == 0.0)
            if horizontal_envelope:
                # nz indexes the horizontal trajectory here, rather than vertical layers.
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',
                        message=r'The reservoir contains more than one cell in the vertical direction \(nz > 1\), but all layers have identical depth values!',
                        category=UserWarning, module=r'darts\.reservoirs\.struct_reservoir')
                    part.init_reservoir(verbose)
            else:
                part.init_reservoir(verbose)
            mesh = part.mesh
            mesh.reverse_and_sort()
            mask = np.asarray(mesh.block_m) < np.asarray(mesh.block_p)
            cell_m.extend(np.asarray(mesh.block_m)[mask] + offset)
            cell_p.extend(np.asarray(mesh.block_p)[mask] + offset)
            tran.extend(np.asarray(mesh.tran)[mask])
            tran_d.extend(np.asarray(mesh.tranD)[mask])
            count = mesh.n_res_blocks
            self.slices[name] = slice(offset, offset + count)
            for field in properties:
                properties[field].extend(np.asarray(getattr(mesh, field)))
            centers.append(np.asarray(getattr(part, 'output_cell_centers', part.discretizer.centroids_all_cells)))
            offset += count
        merged = conn_mesh()
        merged.init(index_vector(cell_m), index_vector(cell_p), value_vector(tran), value_vector(tran_d))
        for field, values in properties.items():
            np.asarray(getattr(merged, field))[:] = values
        self.n = offset
        self.output_cell_centers = np.concatenate(centers)
        self.discretizer = SimpleNamespace(centroids_all_cells=self.output_cell_centers)
        self.volume = np.asarray(merged.volume)
        return merged

    def add_perforation(self, *args, **kwargs):
        """
        Calculate Peaceman coupling in the structured aquifer geometry.
        """
        return self.aquifer.add_perforation(*args, **kwargs)

    def set_boundary_volume(self, boundary_volumes):
        """
        Configure boundary volumes on the individual grids before discretization.
        """
        raise NotImplementedError('Set boundary volumes on each component grid')

    def output_to_vtk(self, ith_step, t, output_directory, prop_names, data):
        """
        Export aquifer and surrounding grids into separate VTK subfolders.
        """
        prop_names = {name: name if name in ('pressure', 'temperature') else label for name, label in prop_names.items()}
        for name, part in self.parts.items():
            part.output_to_vtk(ith_step, t, str(Path(output_directory) / name), prop_names, np.asarray(data)[:, self.slices[name]])
