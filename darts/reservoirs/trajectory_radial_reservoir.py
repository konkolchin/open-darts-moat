import numpy as np

from darts.engines import timer_node
from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir


class TrajectoryRadialReservoir(StructRadialReservoir):
    """
    Axisymmetric radial grid swept along a three-dimensional trajectory.

    Each simulation cell represents a complete annulus around one trajectory
    segment, with a single state. The cells of a segment use its axial length
    and the vertical depth of its center, by default the length and midpoint
    depth of the chord between the segment's two face points.
    The angular sectors generated for VTK output only visualize that annulus;
    they do not add simulation cells or circumferential fluid flow or heat
    transport. Circumferential variations, including gravity segregation around
    inclined or horizontal segments, are not resolved.

    Exported cell centers lie on the trajectory axis: all complete annuli at
    one segment share its center. The discretizer retains radial/axial
    computational coordinates for connection geometry.

    :param timer: Model timer.
    :param xyz_nodes: Trajectory face coordinates with shape ``(nz + 1, 3)`` [m].
    :param dr: Radial cell widths [m].
    :param poro: Cell porosity.
    :param permr: Radial permeability [mD].
    :param permz: Along-trajectory permeability [mD].
    :param R0: Inner grid radius [m].
    :param rcond: Thermal conductivity [kJ/(m day K)].
    :param hcap: Volumetric heat capacity [kJ/(m3 K)].
    :param op_num: Operator-region numbers.
    :param vtk_n_sides: Angular subdivisions used only for VTK visualization.
    :param axial_lengths: Axial length of each segment [m], not shorter than its chord,
        such as the measured-depth length of a curved segment. The cell volumes and
        transmissibilities use these lengths. ``None`` uses the chord lengths.
    :param depths: Vertical depth of the cells of each segment [m]. The cell centers in
        the VTK output stay at the chord midpoints. ``None`` uses their depths.
    """

    def __init__(
        self,
        timer: timer_node,
        xyz_nodes: np.ndarray,
        dr,
        poro,
        permr,
        permz,
        R0: float,
        rcond=181.44,
        hcap=2200.0,
        op_num=0,
        vtk_n_sides: int = 12,
        axial_lengths=None,
        depths=None,
    ):
        xyz_nodes = np.asarray(xyz_nodes, dtype=float)
        if xyz_nodes.ndim != 2 or xyz_nodes.shape[1] != 3 or xyz_nodes.shape[0] < 3:
            raise ValueError("xyz_nodes must have shape (number of segments + 1, 3)")
        if not np.all(np.isfinite(xyz_nodes)):
            raise ValueError("xyz_nodes must contain only finite coordinates")
        if not isinstance(vtk_n_sides, int) or vtk_n_sides < 3:
            raise ValueError("vtk_n_sides must be an integer of at least three")

        segment_vectors = np.diff(xyz_nodes, axis=0)
        segment_lengths = np.linalg.norm(segment_vectors, axis=1)
        if np.any(segment_lengths <= 0):
            raise ValueError("Consecutive trajectory nodes must be distinct")
        centers = 0.5 * (xyz_nodes[:-1] + xyz_nodes[1:])
        lengths = segment_lengths if axial_lengths is None else axial_lengths
        lengths = np.array(lengths, dtype=float)
        z = np.array(centers[:, 2] if depths is None else depths, dtype=float)
        if lengths.shape != segment_lengths.shape or z.shape != lengths.shape:
            raise ValueError("axial_lengths and depths need one value per segment")
        # The 1e-9 margin allows for rounding when an axial length equals its chord.
        if np.any(~np.isfinite(lengths + z) | (lengths < segment_lengths * (1 - 1e-9))):
            msg = "axial_lengths and depths must be finite, axial_lengths at least the chords"
            raise ValueError(msg)

        radial_cell_sizes = np.asarray(dr, dtype=float)
        if radial_cell_sizes.ndim != 1 or radial_cell_sizes.size == 0:
            raise ValueError("dr must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(radial_cell_sizes)) or np.any(radial_cell_sizes <= 0):
            raise ValueError("All radial cell widths must be finite and positive")

        self.xyz_nodes = np.array(xyz_nodes, copy=True)
        self.segment_centers = centers
        self.output_cell_centers = np.repeat(
            self.segment_centers, radial_cell_sizes.size, axis=0
        )
        self.segment_lengths = segment_lengths
        self.axial_lengths = None if axial_lengths is None else lengths
        self.radial_cell_sizes = np.array(radial_cell_sizes, copy=True)
        self.vtk_n_sides = vtk_n_sides

        super().__init__(
            timer=timer,
            nz=segment_lengths.size,
            dr=radial_cell_sizes,
            dz=lengths,
            poro=poro,
            permr=permr,
            permz=permz,
            R0=R0,
            rcond=rcond,
            hcap=hcap,
            op_num=op_num,
            depth=float(self.segment_centers[0, 2]),
        )

        # StructRadialReservoir uses cumulative axial distance as depth. Replace
        # it with true vertical depth while retaining axial length for connection
        # geometry and volumes.
        self.z = z
        self.global_data["depth"] = np.repeat(self.z, self.nx)

    def generate_quarter_radial_grid(self, r_vert, z_vert, filename):
        """
        Generate a full swept tube for VTK output.

        This overrides the straight quarter-cylinder visualization of
        :class:`StructRadialReservoir`. ``z_vert`` and ``filename`` are retained
        for compatibility with the parent-class construction hook.

        :param r_vert: Radial face coordinates [m].
        :param z_vert: Unused parent-class axial coordinates.
        :param filename: Unused parent-class output name.
        """
        del z_vert, filename

        normals, binormals = self._rotation_minimizing_frames(self.xyz_nodes)
        phi = np.linspace(0.0, 2.0 * np.pi, self.vtk_n_sides + 1)
        nr_vertices = len(r_vert)
        n_nodes = self.xyz_nodes.shape[0]

        points = np.empty((phi.size * n_nodes * nr_vertices, 3))

        def point_index(angle_idx: int, node_idx: int, radial_idx: int) -> int:
            return radial_idx + nr_vertices * (node_idx + n_nodes * angle_idx)

        for angle_idx, angle in enumerate(phi):
            radial_direction = np.cos(angle) * normals + np.sin(angle) * binormals
            for node_idx, center in enumerate(self.xyz_nodes):
                start = point_index(angle_idx, node_idx, 0)
                stop = start + nr_vertices
                points[start:stop] = center + np.outer(
                    r_vert, radial_direction[node_idx]
                )

        cells = []
        for angle_idx in range(self.vtk_n_sides):
            for segment_idx in range(n_nodes - 1):
                for radial_idx in range(nr_vertices - 1):
                    cells.append(
                        [
                            point_index(angle_idx, segment_idx, radial_idx),
                            point_index(angle_idx, segment_idx, radial_idx + 1),
                            point_index(angle_idx, segment_idx + 1, radial_idx + 1),
                            point_index(angle_idx, segment_idx + 1, radial_idx),
                            point_index(angle_idx + 1, segment_idx, radial_idx),
                            point_index(angle_idx + 1, segment_idx, radial_idx + 1),
                            point_index(angle_idx + 1, segment_idx + 1, radial_idx + 1),
                            point_index(angle_idx + 1, segment_idx + 1, radial_idx),
                        ]
                    )

        # DARTS uses positive depth downward; ParaView uses positive Z upward.
        points[:, 2] *= -1.0
        self.nphi = self.vtk_n_sides
        self.output_points = points
        self.output_cells = [("hexahedron", np.asarray(cells, dtype=np.int64))]

    @staticmethod
    def _rotation_minimizing_frames(
        xyz_nodes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Construct stable normal and binormal vectors along a polyline.

        :param xyz_nodes: Trajectory face coordinates [m].
        :return: Normal and binormal arrays, each with shape ``(n_nodes, 3)``.
        """
        segment_tangents = np.diff(xyz_nodes, axis=0)
        segment_tangents /= np.linalg.norm(segment_tangents, axis=1)[:, None]

        tangents = np.empty_like(xyz_nodes)
        tangents[0] = segment_tangents[0]
        tangents[-1] = segment_tangents[-1]
        for node_idx in range(1, xyz_nodes.shape[0] - 1):
            tangent = segment_tangents[node_idx - 1] + segment_tangents[node_idx]
            tangent_norm = np.linalg.norm(tangent)
            if tangent_norm < 1.0e-12:
                raise ValueError(
                    "A trajectory cannot reverse direction at a single node"
                )
            tangents[node_idx] = tangent / tangent_norm

        normals = np.empty_like(tangents)
        binormals = np.empty_like(tangents)
        reference = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(reference, tangents[0])) > 0.9:
            reference = np.array([1.0, 0.0, 0.0])
        normals[0] = reference - np.dot(reference, tangents[0]) * tangents[0]
        normals[0] /= np.linalg.norm(normals[0])
        binormals[0] = np.cross(tangents[0], normals[0])

        for node_idx in range(1, xyz_nodes.shape[0]):
            normal = (
                normals[node_idx - 1]
                - np.dot(normals[node_idx - 1], tangents[node_idx]) * tangents[node_idx]
            )
            normal_norm = np.linalg.norm(normal)
            if normal_norm < 1.0e-12:
                normal = (
                    binormals[node_idx - 1]
                    - np.dot(binormals[node_idx - 1], tangents[node_idx])
                    * tangents[node_idx]
                )
                normal_norm = np.linalg.norm(normal)
            normals[node_idx] = normal / normal_norm
            binormals[node_idx] = np.cross(tangents[node_idx], normals[node_idx])

        return normals, binormals
