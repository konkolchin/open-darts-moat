import os
import numpy as np
import meshio
from functools import reduce
from darts.reservoirs.unstruct_reservoir import UnstructReservoir
from darts.input.input_data import InputData

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class UnstructReservoirTH(UnstructReservoir):
    """
    TPFA flow + heat reservoir on the mesh of the THM model (reservoir.UnstructReservoirCustom), with the
    rock data mapped so that the flow engine solves the same equations as the THM engine with the
    mechanics -> flow coupling switched off (idata.other.decouple_geomech).

    What the mapping has to bridge:
    - storage: the THM porosity is phi0_i + cs * (p - p_ref_i) with one rock compressibility cs and p_ref_i
      the depth-gradient pressure of the cell, while the flow engine takes phi0_i * (1 + c * (p - p_ref))
      with c and p_ref per operator region. Cells are therefore grouped into regions of equal porosity and
      depth (storage_dz bins); a region gets c = cs / phi0 and p_ref = the mean p_ref of its cells, which is
      exact for the layers of a box mesh.
    - conduction: the THM Fourier fluxes use the bulk conductivity lambda, the flow engine (1 - phi) * rock_cond,
      so rock_cond = lambda / (1 - phi).
    """
    def __init__(self, timer, idata: InputData, mesh_filename, generate_mesh=False, rock_heat_capacity=None,
                 storage_dz=10.0):
        '''
        :param mesh_filename: mesh.msh to read; for a struct-like (rect_*) case it is (re)written first when
            generate_mesh is True, with the same generator call as the THM reservoir.
        :param rock_heat_capacity: [kJ/m3/K]; None: idata.rock.heat_capacity
        :param storage_dz: [m] depth bin of the storage regions
        '''
        self.idata = idata
        self.storage_dz = storage_dz
        self.rock_heat_capacity = idata.rock.heat_capacity if rock_heat_capacity is None else rock_heat_capacity
        if getattr(idata.other, 'set_props_by_tags', False):
            raise NotImplementedError('UnstructReservoirTH maps the rock data by the reservoir box only '
                                      '(idata.other.set_props_by_tags = False)')
        if generate_mesh and hasattr(idata.other, 'nx'):
            # same box as UnstructReservoirCustom.field_reservoir, so both models solve on one mesh
            from darts.tools.gen_msh import generate_box_3d
            os.makedirs(os.path.dirname(mesh_filename), exist_ok=True)
            generate_box_3d(X=2000, Y=2000, Z=4000, NX=21, NY=21, NZ=21, tags=idata.mesh.tags,
                            is_transfinite=True, is_recombine=True,
                            Xc=idata.other.Xc, Yc=idata.other.Yc, Zc=idata.other.Zc,
                            filename=mesh_filename, write_vtk=False)

        # the rock data depends on the cell centres, so it is set in set_layer_properties
        super().__init__(timer=timer, mesh_file=mesh_filename, permx=1., permy=1., permz=1., poro=1.)
        self.physical_tags['matrix'] = list(idata.mesh.matrix_tags)
        self.physical_tags['boundary'] = list(idata.mesh.bnd_tags.values())

    def get_reservoir_initial_pressure(self, depths):
        # p_ref of the THM engine (UnstructReservoirCustom.get_reservoir_initial_pressure)
        return self.idata.initial.pressure_at_ref_depth + self.idata.initial.pressure_gradient * depths

    def set_layer_properties(self):
        '''
        Per-cell rock data from the reservoir box of the case, as
        UnstructReservoirCustom.set_heterogeneous_props_by_interpolation sets it for the THM model.
        Called by UnstructReservoir.discretize between reading the mesh and computing the transmissibilities.
        '''
        idata = self.idata
        o = idata.other
        d = self.discretizer
        assert d.frac_cells_tot == 0, 'fractures are not supported'
        centers = d.centroids_all_cells[:d.mat_cells_tot]
        self.centers = centers
        z1, z2 = min(o.rsv_top, o.rsv_bottom), max(o.rsv_top, o.rsv_bottom)
        rsv = reduce(np.logical_and, [z1 <= centers[:, 2], centers[:, 2] <= z2,
                                      o.rsv_y1 <= centers[:, 1], centers[:, 1] <= o.rsv_y2,
                                      o.rsv_x1 <= centers[:, 0], centers[:, 0] <= o.rsv_x2])
        self.rsv = rsv
        n = d.mat_cells_tot
        poro = np.where(rsv, idata.rock.porosity, idata.rock.poro_non_rsv)
        perm = np.where(rsv, idata.rock.permx, idata.rock.perm_non_rsv)  # [mD]
        cond_non_rsv = getattr(idata.rock, 'thermal_conductivity_non_rsv', idata.rock.thermal_conductivity)
        cond = np.where(rsv, idata.rock.thermal_conductivity, cond_non_rsv)  # [kJ/m/day/K]

        for i in range(n):
            d.mat_cell_info_dict[i].permeability = np.array([perm[i], perm[i], perm[i]])
        d.perm_x_cell = d.perm_y_cell = d.perm_z_cell = perm
        self.permx = self.permy = self.permz = perm
        self.poro = poro
        self.rcond = cond / (1. - poro)
        self.hcap = np.full(n, float(self.rock_heat_capacity))

        # storage regions, see the class docstring
        cs = idata.rock.compressibility
        assert np.isscalar(cs), 'a per-cell rock compressibility is not supported'
        self.cs = cs
        self.p_ref = self.get_reservoir_initial_pressure(centers[:, 2])
        depth_bin = np.floor(centers[:, 2] / self.storage_dz).astype(np.int64)
        keys = np.stack([poro, depth_bin.astype(float)], axis=1)
        unique_keys, self.op_num = np.unique(keys, axis=0, return_inverse=True)
        self.op_num = self.op_num.ravel().astype(np.int32)
        self.storage_regions = []
        for r, (phi0, _) in enumerate(unique_keys):
            self.storage_regions.append({'p_ref': float(self.p_ref[self.op_num == r].mean()),
                                         'compressibility': cs / phi0, 'porosity': phi0})
        print('TH reservoir: %d matrix cells, %d in the reservoir box, %d storage regions (%g m depth bins)'
              % (n, rsv.sum(), len(self.storage_regions), self.storage_dz))

    def cell_nodes(self, cell_id):
        return self.discretizer.mat_cell_info_dict[cell_id].coord_nodes_to_cell

    def perm_diag(self, cell_id):
        return self.permx[cell_id], self.permy[cell_id], self.permz[cell_id]

    def write_to_vtk(self, output_directory, ith_step, time, cell_data: dict):
        '''
        Write <output_directory>/solution<ith_step>.vtu with matrix cell data (arrays indexed by the
        discretizer cell id) and update solution.pvd.
        '''
        os.makedirs(output_directory, exist_ok=True)
        if not self.vtk_initialized:
            self.discretizer.find_vtk_output_cells()
            self.vtk_initialized = True
            self.vtk_times = {}
        mat_nodes = self.discretizer.vtk_output_nodes_to_cells['matrix']
        mat_idxs = self.discretizer.vtk_output_cell_idxs['matrix']
        data = {name: [np.asarray(values)[np.asarray(idxs)] for idxs in mat_idxs.values()]
                for name, values in cell_data.items()}
        meshio.write(os.path.join(output_directory, 'solution%d.vtu' % ith_step),
                     meshio.Mesh(self.discretizer.mesh_data.points, mat_nodes, cell_data=data))
        self.vtk_times[ith_step] = time
        with open(os.path.join(output_directory, 'solution.pvd'), 'w') as f:
            f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n')
            for step, t in sorted(self.vtk_times.items()):
                f.write('    <DataSet timestep="%s" file="solution%d.vtu"/>\n' % (t, step))
            f.write('  </Collection>\n</VTKFile>\n')
