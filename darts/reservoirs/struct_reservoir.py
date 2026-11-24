import os
import warnings

import numpy as np
from scipy.interpolate import griddata

from darts.engines import (
    conn_mesh,
    index_vector,
    ms_well,
    timer_node,
    value_vector,
)
from darts.reservoirs.mesh.struct_discretizer import StructDiscretizer
from darts.reservoirs.reservoir_base import ReservoirBase


def _grid_to_vtk(*args, **kwargs):
    """pyevtk.hl.gridToVTK with the binary data blocks written by numpy.

    pyevtk's writers call struct.pack in Python for every value, and for every point of
    the interleaved coordinates. Plain contiguous arrays of one dtype are written with
    tobytes() instead: the same bytes, except that float32 signalling NaNs stay
    signalling (pyevtk makes them quiet). Other input goes to pyevtk's writers, which
    keep their checks. pyevtk's writers are restored on return.
    """
    import pyevtk.vtk as vtk
    from pyevtk.hl import gridToVTK

    write_array, write_arrays = vtk.writeArrayToFile, vtk.writeArraysToFile

    def plain(a, like):
        same = type(a) is np.ndarray and (a.dtype, a.size) == (like.dtype, like.size)
        return same and (a.flags.c_contiguous or a.flags.f_contiguous)

    def fast_array(stream, data):
        if not plain(data, data):
            return write_array(stream, data)
        data = np.ravel(data, order="F")
        stream.write(data.astype(data.dtype.newbyteorder("="), copy=False).tobytes())

    def fast_arrays(stream, x, y, z):
        if not all(plain(a, x) for a in (x, y, z)):
            return write_arrays(stream, x, y, z)
        xyz = np.empty((x.size, 3), dtype=x.dtype.newbyteorder("="))  # x0 y0 z0 x1 ...
        for i, a in enumerate((x, y, z)):
            xyz[:, i] = np.ravel(a, order="F")
        stream.write(xyz.tobytes())

    vtk.writeArrayToFile, vtk.writeArraysToFile = fast_array, fast_arrays
    try:
        return gridToVTK(*args, **kwargs)
    finally:
        vtk.writeArrayToFile, vtk.writeArraysToFile = write_array, write_arrays


class StructReservoir(ReservoirBase):
    def __init__(
        self,
        timer: timer_node,
        nx: int,
        ny: int,
        nz: int,
        dx,
        dy,
        dz,
        permx,
        permy,
        permz,
        poro,
        depth=None,
        start_z=0,
        rcond=0,
        hcap=0,
        actnum=1,
        global_to_local=0,
        op_num=0,
        coord=0,
        zcorn=0,
        is_cpg=False,
        cache=False,
    ):
        """
        Class constructor method

        :param timer: timer object to measure discretization time
        :param nx: number of reservoir blocks in the x-direction
        :param ny: number of reservoir blocks in the y-direction
        :param nz: number of reservoir blocks in the z-direction
        :param dx: size of the reservoir blocks in the x-direction (scalar or vector form) [m]
        :param dy: size of the reservoir blocks in the y-direction (scalar or vector form) [m]
        :param dz: size of the reservoir blocks in the z-direction (scalar or vector form) [m]
        :param permx: permeability of the reservoir blocks in the x-direction (scalar or vector form) [mD]
        :param permy: permeability of the reservoir blocks in the y-direction (scalar or vector form) [mD]
        :param permz: permeability of the reservoir blocks in the z-direction (scalar or vector form) [mD]
        :param poro: porosity of the reservoir blocks
        :param depth: nx*ny*nz array of depths in KJI-order (I is the fastest index). If None, will be computed based on geometry (start_z and dz)
        :param start_z: top reservoir depth (a single float value or nx*ny values)
        :param actnum: attribute of activity of the reservoir blocks (all are active by default)
        :param global_to_local: one can define arbitrary indexing (mapping from global to local) for local
          arrays. Default indexing is by X (fastest),then Y, and finally Z (slowest)
        :param op_num: index of required operator set of the reservoir blocks (the first by default).
          Use to introduce PVTNUM, SCALNUM, etc.
        :param coord: COORD keyword values for more accurate geometry during VTK export (no values by default)
        :param zcron: ZCORN keyword values for more accurate geometry during VTK export (no values by default)

        """
        super().__init__(timer, cache)

        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.n = nx * ny * nz
        self.ndims = (nx > 1) + (ny > 1) + (nz > 1)

        dx = self.convert_to_3d_array(dx)
        dy = self.convert_to_3d_array(dy)
        dz = self.convert_to_3d_array(dz)

        permx = self.convert_to_3d_array(permx)
        permy = self.convert_to_3d_array(permy)
        permz = self.convert_to_3d_array(permz)
        self.global_data = {
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "start_z": start_z,
            "poro": poro,
            "permx": permx,
            "permy": permy,
            "permz": permz,
            "rcond": rcond,
            "hcap": hcap,
            "depth": depth,
            "actnum": actnum,
            "op_num": op_num,
        }

        self.actnum = actnum
        self.coord = coord
        self.zcorn = zcorn
        self.is_cpg = is_cpg
        self.global_to_local = global_to_local

        self.boundary_volumes = {
            "xy_minus": None,
            "xy_plus": None,
            "yz_minus": None,
            "yz_plus": None,
            "xz_minus": None,
            "xz_plus": None,
        }
        self.connected_well_segments = {}

    def discretize(self, cache: bool = False, verbose: bool = False) -> conn_mesh:
        self.discretizer = StructDiscretizer(
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            global_data=self.global_data,
            global_to_local=self.global_to_local,
            coord=self.coord,
            zcorn=self.zcorn,
            is_cpg=self.is_cpg,
        )

        self.timer.node["connection list generation"] = timer_node()
        self.timer.node["connection list generation"].start()
        if self.discretizer.is_cpg:
            cell_m, cell_p, tran, tran_thermal = self.discretizer.calc_cpg_discr()
        else:
            cell_m, cell_p, tran, tran_thermal = (
                self.discretizer.calc_structured_discr()
            )
        self.timer.node["connection list generation"].stop()

        volume = self.discretizer.calc_volumes()

        if (
            self.global_data["depth"] is None
        ):  # pick z coordinates from the centers, and change the order from KJI to IJK
            self.global_data["depth"] = self.discretizer.centroids_all_cells[
                :, 2
            ].flatten(order="F")

        # apply actnum filter if needed - all arrays providing a value for a single grid block should be passed
        arrs = [
            self.global_data["poro"],
            self.global_data["rcond"],
            self.global_data["hcap"],
            self.global_data["depth"],
            volume,
            self.global_data['op_num'],
        ]
        self.cell_m, self.cell_p, tran, tran_thermal, arrs_local = (
            self.discretizer.apply_actnum_filter(
                self.actnum, cell_m, cell_p, tran, tran_thermal, arrs
            )
        )
        poro, rcond, hcap, depth, volume, op_num = arrs_local
        self.global_data['global_to_local'] = self.discretizer.global_to_local

        # Assign layer properties
        self.set_layer_properties()

        # Initialize mesh using built connection list
        mesh = conn_mesh()
        mesh.init(
            index_vector(self.cell_m),
            index_vector(self.cell_p),
            value_vector(tran),
            value_vector(tran_thermal),
        )

        # Create numpy arrays wrapped around mesh data (no copying)
        np.array(mesh.poro, copy=False)[:] = poro
        np.array(mesh.rock_cond, copy=False)[:] = rcond
        np.array(mesh.heat_capacity, copy=False)[:] = hcap
        np.array(mesh.depth, copy=False)[:] = depth
        self.volume = np.array(mesh.volume, copy=False)
        self.volume[:] = volume
        np.array(mesh.op_num, copy=False)[:] = op_num

        self.set_boundary_volume(self.boundary_volumes)
        # copy the values of mesh.volume instead of using the pointer
        self.global_data["volume"] = np.array(mesh.volume, copy=True)

        # Give a warning if there is more than one cell in the vertical direction and the depths of all the layers are the same.
        if self.nz > 1 and np.all(depth == depth[0]):
            warnings.warn(
                "The reservoir contains more than one cell in the vertical direction (nz > 1), "
                "but all layers have identical depth values!",
                stacklevel=1,
            )

        return mesh

    def prepare_weno(self, params) -> None:
        """
        Build Cartesian hexahedral WENO2 geometry and attach its static data.

        :param params: Simulation parameters containing WENO setup controls.
        :type params: sim_params
        """
        if self.is_cpg:
            raise ValueError(
                "WENO2 with corner-point geometry requires CPG_Reservoir so the "
                "native face geometry can be retained"
            )

        from darts.discretizer import (
            Discretizer as WenoDiscretizer,
        )
        from darts.discretizer import (
            Mesh as WenoMesh,
        )
        from darts.discretizer import (
            index_vector as discretizer_index_vector,
        )
        from darts.discretizer import (
            value_vector as discretizer_value_vector,
        )

        global_to_local = np.asarray(self.discretizer.global_to_local, dtype=np.int32)
        centroids = np.asarray(
            self.discretizer.centroids_all_cells, dtype=np.float64
        ).reshape(-1)
        sizes = np.column_stack(
            (
                np.asarray(self.discretizer.len_cell_xdir).flatten(order="F"),
                np.asarray(self.discretizer.len_cell_ydir).flatten(order="F"),
                np.asarray(self.discretizer.len_cell_zdir).flatten(order="F"),
            )
        ).reshape(-1)

        self.weno_discr_mesh = WenoMesh()
        self.weno_discr_mesh.build_structured_weno_geometry(
            self.nx,
            self.ny,
            self.nz,
            discretizer_index_vector(global_to_local),
            discretizer_value_vector(centroids),
            discretizer_value_vector(sizes),
        )
        self.weno_discretizer = WenoDiscretizer()
        self.weno_discretizer.set_mesh(self.weno_discr_mesh)
        self.weno_discretizer.prepare_weno_static(
            discretizer_index_vector(np.arange(self.mesh.n_res_blocks, dtype=np.int32)),
            self.mesh.n_res_blocks,
            discretizer_index_vector(np.asarray(self.cell_m, dtype=np.int32)),
            discretizer_index_vector(np.asarray(self.cell_p, dtype=np.int32)),
            params.weno_condition_limit,
            params.weno_max_candidates,
        )
        self._attach_weno_static(self.weno_discretizer.weno)

    def set_boundary_volume(self, boundary_volumes: dict):
        # apply changes
        volume = self.discretizer.volume
        if boundary_volumes["xy_minus"] is not None:
            volume[:, :, 0] = boundary_volumes["xy_minus"]
        if boundary_volumes["xy_plus"] is not None:
            volume[:, :, -1] = boundary_volumes["xy_plus"]
        if boundary_volumes["yz_minus"] is not None:
            volume[0, :, :] = boundary_volumes["yz_minus"]
        if boundary_volumes["yz_plus"] is not None:
            volume[-1, :, :] = boundary_volumes["yz_plus"]
        if boundary_volumes["xz_minus"] is not None:
            volume[:, 0, :] = boundary_volumes["xz_minus"]
        if boundary_volumes["xz_plus"] is not None:
            volume[:, -1, :] = boundary_volumes["xz_plus"]
        # reshape to 1d
        volume = np.reshape(volume, self.discretizer.nodes_tot, order="F")
        # apply actnum and assign to mesh.volume
        self.volume[:] = volume[self.discretizer.local_to_global]

    def add_perforation(
        self,
        well_name: str,
        res_cell_idx: tuple,
        well_seg_idx: int = None,
        well_diameter: float = 0.1524,
        well_index: float = None,
        well_indexD: float = 0.0,
        segment_direction: str = "z_axis",
        skin: float = 0.0,
        ms_epm: bool = None,
        with_peaceman_for_dfm_well: bool = False,
        verbose: bool = False,
    ):
        """
        Function to add a perforation to the well

        :param with_peaceman_for_dfm_well: If True and the well is of type DFM, it uses the modified Darcy's law based
                                           on the Peaceman model. Otherwise, it uses the Darcy's law without modification.
        :type with_peaceman_for_dfm_well: bool
        """
        well = self.get_well(well_name)

        # calculate well index and get local index of reservoir block
        i, j, k = res_cell_idx
        if well.ms_type == ms_well.MS_Type.EPM:
            assert well_seg_idx is None, (
                "If the well is of the EPM type, well_seg_idx must not be specified!"
            )
            assert with_peaceman_for_dfm_well is False, (
                "with_peaceman_for_dfm_well can be True only if the well type is DFM!"
            )
            res_block_local, wi, wid = self.discretizer.calc_well_index(
                i,
                j,
                k,
                well_diameter=well_diameter,
                segment_direction=segment_direction,
                skin=skin,
            )
        elif well.ms_type == ms_well.MS_Type.DFM:
            assert well_seg_idx is not None, (
                "If the well is of the DFM type, well_seg_idx must be specified!"
            )
            assert ms_epm is None, (
                "If the well is of the DFM type, ms_epm must not be specified!"
            )
            res_block_local, wi, wid = self.discretizer.calc_well_index_for_dfm_well(
                i,
                j,
                k,
                well_diameter=well_diameter,
                segment_direction=segment_direction,
                with_peaceman=with_peaceman_for_dfm_well,
                skin=skin,
            )

        if well_index is None:
            well_index = wi

        if well_indexD is None:
            well_indexD = wid

        if well.ms_type == ms_well.MS_Type.EPM:
            # set well segment index (well block) equal to index of perforation layer
            if ms_epm:
                well_block = len(well.perforations)
            else:
                well_block = 0
        elif well.ms_type == ms_well.MS_Type.DFM:
            # Subtract 2 from the specified well_seg_idx because the index is 1-based here and DFM wells don't have the ghost cell.
            well_block = well_seg_idx - 2

        # add completion only if target block is active
        if res_block_local > -1:
            if well.ms_type == ms_well.MS_Type.EPM:
                if len(well.perforations) == 0:  # if adding the first perforation
                    well.well_head_depth = np.array(self.mesh.depth, copy=False)[
                        res_block_local
                    ]
                    well.well_body_depth = well.well_head_depth
                    if self.discretizer.is_cpg:  # No modification is made for cpg
                        dx, dy, dz = self.discretizer.calc_cell_dimensions(
                            i - 1, j - 1, k - 1
                        )
                        # TODO: need segment_depth_increment and segment_length logic
                        if segment_direction == "z_axis":
                            well.segment_depth_increment = dz
                        elif segment_direction == "x_axis":
                            well.segment_depth_increment = dx
                        else:
                            well.segment_depth_increment = dy
                    else:
                        well.segment_depth_increment = self.discretizer.len_cell_zdir[
                            i - 1, j - 1, k - 1
                        ]

                    well.segment_volume *= well.segment_depth_increment
                else:  # update well depth
                    well.well_head_depth = min(
                        well.well_head_depth,
                        np.array(self.mesh.depth, copy=False)[res_block_local],
                    )
                    well.well_body_depth = well.well_head_depth

            for p in well.perforations:
                if p[0] == well_block and p[1] == res_block_local:
                    print(
                        f'Neglected duplicate perforation for well {well.name} to block [{i:d}, {j:d}, {k:d}]'
                    )
                    return

            well.perforations = well.perforations + [
                (well_block, res_block_local, well_index, well_indexD)
            ]

            if verbose:
                print(
                    f'Added perforation for well {well.name} to block {res_block_local:d} '
                    f'[{i:d}, {j:d}, {k:d}] with WI={well_index:f} and WID={well_indexD:f}'
                )
        else:
            if verbose:
                print(
                    f'Neglected perforation for well {well.name} to block [{i:d}, {j:d}, {k:d}] (inactive block)'
                )
            return

        assert well_index >= 0
        assert well_indexD >= 0

        return

    def find_cell_index(self, coord: list | np.ndarray) -> int:
        """
        Function to find nearest cell to specified coordinate

        :param coord: XYZ-coordinates
        :type coord: list or np.ndarray
        :returns: Index of cell
        :rtype: int
        """
        min_dis = None
        idx = None
        for j, centroid in enumerate(self.discretizer.centroids_all_cells):
            dis = np.linalg.norm(np.array(coord) - centroid)
            if (min_dis is not None and dis < min_dis) or min_dis is None:
                min_dis = dis
                idx = j
        return idx

    def convert_to_3d_array(self, data):
        """
        Class method which converts the data object (scalar or vector) to a true 3D array (Nx,Ny,Nz)

        :param data: any type of data, e.g. permeability of the cells (scalar, vector, or array form)
        :return data: true data 3D data array
        """
        if np.isscalar(data):
            if not isinstance(data, int):
                data = data * np.ones((self.nx, self.ny, self.nz), dtype=type(data))
            else:
                data = data * np.ones((self.nx, self.ny, self.nz))
        else:
            if data.ndim == 1:
                # make 3d array if 1d array is passed with lenght nx or ny or nz
                data_array = np.zeros((self.nx, self.ny, self.nz))
                if data.size == self.nz:
                    for k in range(self.nz):
                        data_array[:, :, k] = data[k]
                    data = data_array
                elif data.size == self.ny:
                    for j in range(self.ny):
                        data_array[:, j, :] = data[j]
                    data = data_array
                elif data.size == self.nx:
                    for i in range(self.nx):
                        data_array[i, :, :] = data[i]
                    data = data_array
                else:
                    assert data.size == self.n, (
                        f"size is {data.size} instead of {self.n}"
                    )
                data = np.reshape(data, (self.nx, self.ny, self.nz), order="F")
            else:
                assert data.shape == (
                    self.nx,
                    self.ny,
                    self.nz,
                ), f"shape is {data.shape} instead of {(self.nx, self.ny, self.nz)}"
        return data

    def get_cell_cpg_widths(self):
        assert self.discretizer.is_cpg

        dx = np.zeros(self.nx * self.ny * self.nz)
        dy = np.zeros(self.nx * self.ny * self.nz)
        dz = np.zeros(self.nx * self.ny * self.nz)
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    id = i + self.nx * (j + k * self.ny)
                    dx[id], dy[id], dz[id] = self.discretizer.calc_cell_dimensions(
                        i, j, k
                    )
        dx *= self.global_data["actnum"]
        dy *= self.global_data["actnum"]
        dz *= self.global_data["actnum"]
        return dx, dy, dz

    def get_cell_cpg_widths_new(self):
        assert self.discretizer.is_cpg
        dx = self.discretizer.convert_to_flat_array(
            np.fabs(
                self.discretizer.cell_data["faces"][:, :, :, 1, 1]
                - self.discretizer.cell_data["faces"][:, :, :, 0, 1]
            )[:, :, :, 0],
            "dx",
        )
        dy = self.discretizer.convert_to_flat_array(
            np.fabs(
                self.discretizer.cell_data["faces"][:, :, :, 3, 1]
                - self.discretizer.cell_data["faces"][:, :, :, 2, 1]
            )[:, :, :, 1],
            "dy",
        )
        dz = self.discretizer.convert_to_flat_array(
            np.fabs(
                self.discretizer.cell_data["faces"][:, :, :, 5, 1]
                - self.discretizer.cell_data["faces"][:, :, :, 4, 1]
            )[:, :, :, 2],
            "dz",
        )
        dx *= self.global_data["actnum"]
        dy *= self.global_data["actnum"]
        dz *= self.global_data["actnum"]
        return dx, dy, dz

    def init_vtk(self, output_directory: str, export_grid_data: bool = True):
        """
        Method to initialize objects required for output of structured reservoir into `.vtk` format.
        This method can also export the mesh properties, e.g. porosity, permeability, etc.

        :param output_directory: Path for output
        :type output_directory: str
        :param export_grid_data: Switch for mesh properties output, default is True
        :type export_grid_data: bool
        """
        self.vtk_initialized = True
        self.vtk_z = 0
        self.vtk_y = 0
        self.vtk_x = 0
        self.vtk_filenames_and_times = {}
        self.vtkobj = 0

        if np.isscalar(self.coord):
            # Usual structured grid generated from DX, DY, DZ, DEPTH
            self.vtk_grid_type = 0
        else:
            # CPG grid from COORD ZCORN
            self.vtk_grid_type = 1

        if self.vtk_grid_type == 0:
            if (
                (self.n == self.nx)
                or (self.n == self.ny)
                or (self.n == self.nz)
                or (self.ny == 1)
            ):
                self.generate_vtk_grid(
                    compute_depth_by_dz_sum=False
                )  # Add this (if condition) for special 1D or 2D crossection
            else:
                self.generate_vtk_grid()
        else:
            self.generate_cpg_vtk_grid()

        if export_grid_data:
            cell_data = {}
            mesh_geom_dtype = np.float32
            for key, data in self.global_data.items():
                if np.isscalar(data):
                    if type(data) is int:
                        cell_data[key] = data * np.ones(
                            self.discretizer.nodes_tot, dtype=int
                        )
                    elif type(data) is float:
                        cell_data[key] = data * np.ones(
                            self.discretizer.nodes_tot, dtype=mesh_geom_dtype
                        )
                else:
                    cell_data[key] = np.array(data).flatten(order="F")
            mesh_filename = output_directory + "/mesh"

            if self.vtk_grid_type == 0:
                _grid_to_vtk(
                    mesh_filename,
                    self.vtk_x,
                    self.vtk_y,
                    self.vtk_z,
                    cellData=cell_data,
                )
            else:
                for key, _value in cell_data.items():
                    self.vtkobj.AppendScalarData(
                        key, cell_data[key][self.global_data["actnum"] == 1]
                    )

                self.vtkobj.Write2VTU(mesh_filename)
                if len(self.vtk_filenames_and_times) == 0:
                    self.vtkobj.cell_data.clear()
        return

    def output_to_vtk(
        self,
        ith_step: int,
        t: float,
        output_directory: str,
        prop_names: list,
        data: dict,
    ):
        """
        Function to export reservoir results of structured reservoir at timestamp t into `.vtk` format.

        :param ith_step: i'th reporting step
        :type ith_step: int
        :param t: Current time [days]
        :type t: float
        :param output_directory: Path to save .vtk file
        :type output_directory: str
        :param prop_names: List of keys for properties
        :type prop_names: list
        :param data: Data for output
        :type data: dict
        """
        from pyevtk.vtk import VtkGroup

        # only for the first export call
        os.makedirs(output_directory, exist_ok=True)
        if not self.vtk_initialized:
            self.init_vtk(output_directory)

        vtk_file_name = output_directory + f'/solution_ts{ith_step}'

        cell_data = {}
        for i, name in enumerate(prop_names):
            local_data = data[i]
            global_array = (
                np.ones(self.discretizer.nodes_tot, dtype=local_data.dtype) * np.nan
            )
            global_array[self.discretizer.local_to_global] = local_data
            cell_data[prop_names[name]] = global_array

        if self.vtk_grid_type == 0:
            vtk_file_name = _grid_to_vtk(
                vtk_file_name, self.vtk_x, self.vtk_y, self.vtk_z, cellData=cell_data
            )
        else:
            for key, _value in cell_data.items():
                self.vtkobj.AppendScalarData(
                    key, cell_data[key][self.global_data["actnum"] == 1]
                )

            vtk_file_name = self.vtkobj.Write2VTU(vtk_file_name)
            if len(self.vtk_filenames_and_times) == 0:
                self.vtkobj.cell_data.clear()

        # in order to have correct timesteps in Paraview, write down group file
        # since the library in use (pyevtk) requires the group file to call .save() method in the end,
        # and does not support reading, track all written files and times and re-write the complete
        # group file every time

        self.vtk_filenames_and_times[vtk_file_name] = t
        vtk_group = VtkGroup(os.path.join(output_directory, "solution"))
        for fname, t in self.vtk_filenames_and_times.items():
            vtk_group.addFile(fname, t)
        vtk_group.save()

    def generate_vtk_grid(
        self, strict_vertical_layers=True, compute_depth_by_dz_sum=True
    ):
        # interpolate 2d array using grid (xx, yy) and specified method
        def interpolate_slice(xx, yy, array, method):
            array = np.ma.masked_invalid(array)
            # get only the valid values
            x1 = xx[~array.mask]
            y1 = yy[~array.mask]
            newarr = array[~array.mask]
            array = griddata((x1, y1), newarr.ravel(), (xx, yy), method=method)
            return array

        def interpolate_zeroes_2d(array):
            array[array == 0] = np.nan
            x = np.arange(0, array.shape[1])
            y = np.arange(0, array.shape[0])
            xx, yy = np.meshgrid(x, y)

            # stage 1 - fill in interior data using cubic interpolation
            array = interpolate_slice(xx, yy, array, "cubic")
            # stage 2 - fill exterior data using nearest
            array = interpolate_slice(xx, yy, array, "nearest")
            return array

        def interpolate_zeroes_3d(array_3d):
            if array_3d[array_3d == 0].size > 0:
                array_3d[array_3d == 0] = np.nan
                x = np.arange(0, array_3d.shape[1])
                y = np.arange(0, array_3d.shape[0])
                xx, yy = np.meshgrid(x, y)
                # slice array over third dimension
                for k in range(array_3d.shape[2]):
                    array = array_3d[:, :, k]
                    if array[not np.isnan(array)].size > 3:
                        # stage 1 - fill in interior data using cubic interpolation
                        array = interpolate_slice(xx, yy, array, "cubic")

                    if array[not np.isnan(array)].size > 0:
                        # stage 2 - fill exterior data using nearest
                        array_3d[:, :, k] = interpolate_slice(xx, yy, array, "nearest")
                    else:
                        if k > 0:
                            array_3d[:, :, k] = np.mean(array_3d[:, :, k - 1])
                        else:
                            array_3d[:, :, k] = np.mean(array_3d)

            return array_3d

        nx = self.discretizer.nx
        ny = self.discretizer.ny
        nz = self.discretizer.nz

        # consider 16-bit float is enough for mesh geometry
        mesh_geom_dtype = np.float32

        # get tops from depths
        if np.isscalar(self.global_data["depth"]):
            tops = self.global_data["depth"] * np.ones((nx, ny))
            compute_depth_by_dz_sum = True
        elif compute_depth_by_dz_sum:
            tops = self.global_data["depth"][: nx * ny]
            tops = np.reshape(tops, (nx, ny), order="F").astype(mesh_geom_dtype)
        else:
            depths = np.reshape(
                self.global_data["depth"], (nx, ny, nz), order="F"
            ).astype(mesh_geom_dtype)

        # tops_avg = np.mean(tops[tops > 0])
        # tops[tops <= 0] = 2000

        # average x-s of the left planes for the left cross-section (i=1)
        lefts = 0 * np.ones((ny, nz))
        # average y-s of the front planes for the front cross_section (j=1)
        fronts = 0 * np.ones((nx, nz))

        self.vtk_x = np.zeros((nx + 1, ny + 1, nz + 1), dtype=mesh_geom_dtype)
        self.vtk_y = np.zeros((nx + 1, ny + 1, nz + 1), dtype=mesh_geom_dtype)
        self.vtk_z = np.zeros((nx + 1, ny + 1, nz + 1), dtype=mesh_geom_dtype)

        if compute_depth_by_dz_sum:
            tops = interpolate_zeroes_2d(tops)
            tops_padded = np.pad(tops, 1, "edge")
        else:
            depths_padded = np.pad(depths, 1, "edge").astype(mesh_geom_dtype)
        lefts_padded = np.pad(lefts, 1, "edge")
        fronts_padded = np.pad(fronts, 1, "edge")

        dx_padded = np.pad(self.discretizer.len_cell_xdir, 1, "edge").astype(
            mesh_geom_dtype
        )
        dy_padded = np.pad(self.discretizer.len_cell_ydir, 1, "edge").astype(
            mesh_geom_dtype
        )
        dz_padded = np.pad(self.discretizer.len_cell_zdir, 1, "edge").astype(
            mesh_geom_dtype
        )

        if strict_vertical_layers:
            print("Interpolating missing data in DX...")
            dx_padded_top = interpolate_zeroes_2d(dx_padded[:, :, 0])
            dx_padded = np.repeat(
                dx_padded_top[:, :, np.newaxis], dx_padded.shape[2], axis=2
            )

            print("Interpolating missing data in DY...")
            dy_padded_top = interpolate_zeroes_2d(dy_padded[:, :, 0])
            dy_padded = np.repeat(
                dy_padded_top[:, :, np.newaxis], dy_padded.shape[2], axis=2
            )
        else:
            print("Interpolating missing data in DX...")
            interpolate_zeroes_3d(dx_padded)
            print("Interpolating missing data in DY...")
            interpolate_zeroes_3d(dy_padded)

        # DZ=0 can actually be correct values in case of zero-thickness inactive blocks
        # So we don`t need to interpolate them

        # print("Interpolating missing data in DZ...")
        # interpolate_zeroes_3d(dz_padded)

        if not compute_depth_by_dz_sum:
            print("Interpolating missing data in DEPTH...")
            interpolate_zeroes_3d(depths_padded)

        # initialize k=0 as sum of 4 neighbours
        if compute_depth_by_dz_sum:
            self.vtk_z[:, :, 0] = (
                tops_padded[:-1, :-1]
                + tops_padded[:-1, 1:]
                + tops_padded[1:, :-1]
                + tops_padded[1:, 1:]
            ) / 4
        else:
            self.vtk_z[:, :, 0] = (
                depths_padded[:-1, :-1, 0]
                - dz_padded[:-1, :-1, 0] / 2
                + depths_padded[:-1, 1:, 0]
                - dz_padded[:-1, 1:, 0] / 2
                + depths_padded[1:, :-1, 0]
                - dz_padded[1:, :-1, 0] / 2
                + depths_padded[1:, 1:, 0]
                - dz_padded[1:, 1:, 0] / 2
            ) / 4
        # initialize i=0
        self.vtk_x[0, :, :] = (
            lefts_padded[:-1, :-1]
            + lefts_padded[:-1, 1:]
            + lefts_padded[1:, :-1]
            + lefts_padded[1:, 1:]
        ) / 4
        # initialize j=0
        self.vtk_y[:, 0, :] = (
            fronts_padded[:-1, :-1]
            + fronts_padded[:-1, 1:]
            + fronts_padded[1:, :-1]
            + fronts_padded[1:, 1:]
        ) / 4

        # assign the rest coordinates by averaged size of neigbouring cells
        if compute_depth_by_dz_sum:
            self.vtk_z[:, :, 1:] = (
                dz_padded[:-1, :-1, 1:-1]
                + dz_padded[:-1, 1:, 1:-1]
                + dz_padded[1:, :-1, 1:-1]
                + dz_padded[1:, 1:, 1:-1]
            ) / 4
        else:
            self.vtk_z[:, :, 1:] = (
                depths_padded[:-1, :-1, 1:-1]
                + dz_padded[:-1, :-1, 1:-1] / 2
                + depths_padded[:-1, 1:, 1:-1]
                + dz_padded[:-1, 1:, 1:-1] / 2
                + depths_padded[1:, :-1, 1:-1]
                + dz_padded[1:, :-1, 1:-1] / 2
                + depths_padded[1:, 1:, 1:-1]
                + dz_padded[1:, 1:, 1:-1] / 2
            ) / 4

        self.vtk_x[1:, :, :] = (
            dx_padded[1:-1, :-1, :-1]
            + dx_padded[1:-1, :-1, 1:]
            + dx_padded[1:-1, 1:, :-1]
            + dx_padded[1:-1, 1:, 1:]
        ) / 4

        self.vtk_y[:, 1:, :] = (
            dy_padded[:-1, 1:-1, :-1]
            + dy_padded[:-1, 1:-1, 1:]
            + dy_padded[1:, 1:-1, :-1]
            + dy_padded[1:, 1:-1, 1:]
        ) / 4

        self.vtk_x = np.cumsum(self.vtk_x, axis=0)
        self.vtk_y = np.cumsum(self.vtk_y, axis=1)
        if compute_depth_by_dz_sum:
            self.vtk_z = np.cumsum(self.vtk_z, axis=2)

        # convert to negative coordinate
        z_scale = -1
        self.vtk_z *= z_scale

    def generate_cpg_vtk_grid(self):
        from darts.tools import GRDECL2VTK

        self.vtkobj = GRDECL2VTK.GeologyModel()
        self.vtkobj.GRDECL_Data.COORD = self.coord
        self.vtkobj.GRDECL_Data.ZCORN = self.zcorn
        self.vtkobj.GRDECL_Data.NX = self.nx
        self.vtkobj.GRDECL_Data.NY = self.ny
        self.vtkobj.GRDECL_Data.NZ = self.nz
        self.vtkobj.GRDECL_Data.N = self.n
        self.vtkobj.GRDECL_Data.GRID_type = "CornerPoint"
        self.vtkobj.GRDECL2VTK(self.global_data["actnum"])
        # self.vtkobj.decomposeModel()
