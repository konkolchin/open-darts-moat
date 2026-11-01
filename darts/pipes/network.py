"""
DFM series connections and finite-volume, well-mixed plenum junctions.
"""

from dataclasses import dataclass

import numpy as np

from darts.engines import (
    ms_well,
    ms_well_vector,
    pipe_network_boundaries,
    pipe_publish_network,
    well_control_iface,
)
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.pipe import Pipe


@dataclass
class NetworkConnection:
    first: tuple[str, int]
    second: tuple[str, int]
    pipe: Pipe


class DFMPipeNetwork:
    """
    Connect existing DFM storage cells using explicitly configured pipe links.

    Series ports require equal area and preserve accepted momentum transport.
    A plenum is one existing finite-volume cell shared by all incident ports,
    with negligible mean momentum at its center. Its walls supply the unresolved
    momentum reaction. Component/energy storage and mixing use the engine's
    conservation equations. This low-Mach model does not predict tee losses,
    kinetic-energy thermalization or a vector junction momentum solution.

    Configure the network in the model's set_wells method, before mesh sorting.
    All ports must use the same physics/property region. Controlled wellhead
    rows and prescribed momentum sources cannot serve as internal ports.
    """

    def __init__(self, model):
        if getattr(model, 'pipe_network', None) is not None:
            raise ValueError("A model already has a pipe network")
        self.model = model
        model.pipe_network = self
        model.reservoir.pipe_network = self
        self.connections = []
        self.plenums = {}
        self._mesh_installed = False
        self._ready = False
        self._runtimes = []
        self._ports = []
        self._owners = []
        self._components = []

    def _node(self, node: tuple[str, int]) -> tuple[str, int]:
        name, segment = node
        well = self.model.reservoir.get_well(name)
        if (
            well is None
            or well.ms_type != ms_well.MS_Type.DFM
            or name not in self.model.wells
        ):
            raise ValueError("Network ports require a configured DFM pipe")
        if segment == -1:
            segment = well.num_segments - 1
        if not isinstance(segment, int) or not 0 <= segment < well.num_segments:
            raise ValueError("Invalid network segment index")
        return name, segment

    def _well(self, node):
        return self.model.reservoir.get_well(node[0])

    def _block(self, node) -> int:
        return self._well(node).well_head_idx + node[1]

    def add_plenum(self, name: str, node: tuple[str, int], volume: float) -> None:
        """
        Designate one shared storage cell as a well-mixed finite-volume plenum.

        :param name: Unique junction name.
        :param node: Existing pipe name and zero-based segment index (-1 is last).
        :param volume: Actual plenum fluid volume [m3], replacing this cell's volume.
        """
        if self._mesh_installed:
            raise RuntimeError("Configure plenums before mesh initialization")
        node = self._node(node)
        if name in self.plenums or node in self.plenums.values():
            raise ValueError("Duplicate plenum name or storage cell")
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("Plenum volume must be positive and finite")
        self.plenums[name] = node
        self._well(node).segment_volumes[node[1]] = float(volume)
        self.model.wells[node[0]].geometry.segment_volumes[node[1]] = float(volume)

    def connect(
        self,
        name: str,
        first: tuple[str, int],
        second: tuple[str, int],
        distance: float,
        pipe_ID: float,
        wall_roughness: float = 5e-5,
        **pipe_options,
    ) -> Pipe:
        """
        Add a DFM momentum connection without duplicating endpoint storage.

        :param name: Unique link name.
        :param first: First storage node, defining positive link orientation.
        :param second: Second storage node.
        :param distance: Distance along the link between the node centers [m].
        :param pipe_ID: Link inner diameter [m].
        :param wall_roughness: Link roughness [m].
        :param pipe_options: Pipe closure, backend and derivative configuration.
        :return: Link Pipe, which may receive equipment before native configuration.
        """
        if self._mesh_installed:
            raise RuntimeError("Configure network links before mesh initialization")
        first, second = self._node(first), self._node(second)
        if (
            first == second
            or any(link.pipe.name == name for link in self.connections)
            or name in self.model.wells
        ):
            raise ValueError("Invalid or duplicate network connection name/endpoints")
        pair = frozenset((first, second))
        if any(
            frozenset((link.first, link.second)) == pair for link in self.connections
        ):
            raise ValueError("Duplicate network endpoint pair")
        if first[0] == second[0] and abs(first[1] - second[1]) == 1:
            raise ValueError("Network connection duplicates an existing pipe edge")
        dz = (
            self._well(second).segment_depths[second[1]]
            - self._well(first).segment_depths[first[1]]
        )
        if (
            not np.isfinite(distance)
            or distance <= 0
            or abs(dz) > distance * (1 + 1e-12)
        ):
            raise ValueError(
                "Network distance must be finite, positive and consistent with endpoint depths"
            )
        angle = float(np.degrees(np.arccos(np.clip(dz / distance, -1, 1))))
        geometry = PipeGeometry(
            name, [distance, distance], pipe_ID, angle, wall_roughness
        )
        pipe_options.setdefault('drift_flux_model', 'tang_2019')
        if pipe_options.get('source_sinks') or pipe_options.get(
            'exclude_top_control_block_from_velocity'
        ):
            raise ValueError(
                "Network links cannot carry wellhead exclusions or prescribed momentum boundaries"
            )
        pipe = Pipe(
            name,
            geometry,
            self.model.physics,
            self.model.reservoir,
            None,
            **pipe_options,
        )
        self.connections.append(NetworkConnection(first, second, pipe))
        return pipe

    def _validate_ports(self) -> None:
        occupied = set()
        plenums = set(self.plenums.values())
        for link in self.connections:
            for node in (link.first, link.second):
                if node in plenums:
                    continue
                well, pipe = self._well(node), self.model.wells[node[0]]
                if node[1] not in (0, well.num_segments - 1) or node in occupied:
                    raise ValueError(
                        "An ordinary network port must be a unique pipe endpoint; use a plenum for branching"
                    )
                if not np.isclose(
                    pipe.geometry.pipe_internal_A,
                    link.pipe.geometry.pipe_internal_A,
                    rtol=1e-12,
                    atol=0,
                ):
                    raise ValueError(
                        "Ordinary series ports require equal pipe and link areas"
                    )
                occupied.add(node)

    def install_mesh_connections(self) -> None:
        """
        Add marked DFM connections after well allocation and before mesh sorting.
        """
        if self._mesh_installed:
            raise RuntimeError("Network mesh connections have already been installed")
        self._validate_ports()
        for link in self.connections:
            self.model.reservoir.mesh.add_conn(
                self._block(link.first),
                self._block(link.second),
                link.pipe.geometry.pipe_internal_A,
                0.0,
                True,
            )
        self._mesh_installed = True

    def invalidate(self) -> None:
        """
        Discard native links and history mappings after an engine reset.
        """
        for link in self.connections:
            link.pipe.invalidate_native()
        self._runtimes, self._components, self._owners, self._ports = [], [], [], []
        self._ready = False

    def _configure(self) -> None:
        if not self._mesh_installed:
            raise RuntimeError(
                "Configure the pipe network in set_wells before model initialization"
            )
        self._validate_ports()
        all_nodes = set(self.plenums.values())
        for link in self.connections:
            all_nodes.update((link.first, link.second))
        for node in all_nodes:
            well, pipe = self._well(node), self.model.wells[node[0]]
            if (
                node[1] == 0
                and well.control.get_well_control_type() != well_control_iface.NONE
            ):
                raise ValueError(
                    "An internal network port cannot replace a controlled wellhead row"
                )
            if any(
                source.segment_idx == node[1] for source in pipe.source_sinks.values()
            ):
                raise ValueError(
                    "Internal network ports cannot carry prescribed momentum boundaries"
                )
        for name in {node[0] for node in all_nodes}:
            self.model.wells[name]._network_managed = True
        self._components = [
            self.model.wells[well.name]
            for well in self.model.reservoir.wells
            if well.ms_type == ms_well.MS_Type.DFM
        ]
        for pipe in self._components:
            pipe._ensure_native()
            if pipe.native.accepted_steps:
                raise RuntimeError(
                    "Configure network connectivity before the first timestep"
                )
        parent = {pipe.name: i for i, pipe in enumerate(self._components)}
        self._owners = [self._well(link.first) for link in self.connections]
        for link in self.connections:
            link.pipe.configure_native(
                block_ids=[self._block(link.first), self._block(link.second)]
            )
            link.pipe._network_managed = True
        self._components += [link.pipe for link in self.connections]
        self._runtimes = [pipe.native for pipe in self._components]
        blocks = [list(runtime.block_ids) for runtime in self._runtimes]
        plenums = set(self.plenums.values())
        for node in plenums:
            index = parent[node[0]]
            self._runtimes[index].set_plenum_segment(
                blocks[index].index(self._block(node))
            )
        first_link = len(self._components) - len(self.connections)
        self._ports = []
        for k, link in enumerate(self.connections, first_link):
            for side, node in enumerate((link.first, link.second)):
                if node in plenums:
                    self._runtimes[k].set_plenum_segment(side)
                else:
                    index = parent[node[0]]
                    local = blocks[index].index(self._block(node))
                    if local not in (0, len(blocks[index]) - 1):
                        raise ValueError(
                            "A continuation port must be a physical pipe endpoint"
                        )
                    parent_side = 0 if local == 0 else 1
                    edge = 0 if parent_side == 0 else len(blocks[index]) - 2
                    self._ports.extend(
                        [(index, parent_side, k, 0), (k, side, index, edge)]
                    )
        self._ready = True

    def prepare(self, iteration: int) -> None:
        """
        Freeze accepted neighbor momentum for the new timestep attempt in C++.
        """
        if not self._ready:
            self._configure()
        if any(
            pipe.native is not runtime
            for pipe, runtime in zip(self._components, self._runtimes, strict=False)
        ):
            raise RuntimeError(
                "Reset the model after independently reconfiguring a network pipe"
            )
        if iteration == 0:
            if len({runtime.accepted_steps for runtime in self._runtimes}) > 1:
                raise RuntimeError(
                    "Reset the complete model after changing one network pipe's history"
                )
            pipe_network_boundaries(self._runtimes, self._ports)

    def evaluate(self, dt: float, time: float, iteration: int) -> None:
        """
        Evaluate native link velocities and publish them once per owning well.
        """
        engine = self.model.physics.engine
        for link in self.connections:
            link.pipe.native.evaluate_network(engine, dt, time, iteration)
        pipe_publish_network(
            [link.pipe.native for link in self.connections],
            engine,
            ms_well_vector(self._owners),
        )

    def apply_equipment_energy(self, dt: float) -> None:
        """
        Add each link's shaft work once to its downstream storage node.
        """
        for link, owner in zip(self.connections, self._owners, strict=False):
            link.pipe.apply_equipment_energy(self.model.physics.engine, owner, dt)

    def accept(self) -> None:
        """
        Accept link histories only after the complete coupled solve converges.
        """
        for link in self.connections:
            link.pipe.accept_pipe_state()
