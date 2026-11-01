from darts.engines import ms_well, timer_node
from darts.models.darts_model import DartsModel


class DFMPipeModel(DartsModel):
    """
    Base class for models with drift-flux model (DFM) pipes.

    In a DFM well (``ms_well.MS_Type.DFM``), the phase velocities at the segment
    interfaces come from a drift-flux model that a :class:`~darts.pipes.pipe.Pipe`
    object configures in Python and evaluates through its C++ runtime. In every assembly of the linear
    system, the Newton solver calls :meth:`assemble_dfm_linear_system`, which runs
    :meth:`update_dfm_well_vels_and_ders` after the engine has evaluated the operators
    of the current state, so these velocities and their derivatives reach the engine
    before it assembles the Jacobian and residual. After every
    converged timestep, :meth:`after_converged_timestep` stores the state of each
    pipe, from which the next timestep starts. :meth:`DartsModel.init` raises
    ``TypeError`` for a model with DFM wells that does not derive from this class.

    A derived model adds its DFM wells in :meth:`set_wells` and stores the pipe of each
    of them in :attr:`wells` under the well name::

        def set_wells(self):
            self.wells = {"I1": Pipe("I1", geometry, self.physics, self.reservoir, ic)}
            self.reservoir.add_well("I1", ms_well.MS_Type.DFM, well_geometry=geometry)

    DFM wells run only on the CPU platform. To combine DFM wells with live plots, list
    :class:`~darts.pipes.viz.plot_live.DartsModelWithLivePlots` first among the base
    classes: ``class Model(DartsModelWithLivePlots, DFMPipeModel)``.

    :ivar wells: Pipe of each DFM well, keyed by well name
    """

    def __init__(self):
        """
        Initialize the model and its DFM well collection.
        """
        super().__init__()
        self.wells = {}
        self.pipe_network = None

    def init(self, discr_type: str = "tpfa", platform: str = "cpu", *args, **kwargs):
        """
        Initialize the model as :meth:`DartsModel.init` does, which takes the same
        arguments.

        :param discr_type: Discretization type, passed to :meth:`DartsModel.init`
        :param platform: Platform; must be ``'cpu'``, the only one with DFM wells
        :raises ValueError: If ``platform`` is not ``'cpu'``
        """
        if platform != "cpu":
            raise ValueError(
                f"DFM wells run only on the CPU platform, not on platform={platform!r}."
            )
        super().init(discr_type, platform, *args, **kwargs)
        self.timer.node["simulation"].node["jacobian assembly"].node[
            "eval_dfm_vels_and_ders"
        ] = timer_node()

    def reset(self):
        """
        Reset the engine and invalidate native pipe layouts and accepted history.
        """
        super().reset()
        for pipe in self.wells.values():
            pipe.invalidate_native()
        if self.pipe_network is not None:
            self.pipe_network.invalidate()

    def set_output(self, *args, **kwargs):
        """
        Set up the output as :meth:`DartsModel.set_output` does, which takes the same
        arguments, and give it the pipes of the DFM wells, whose geometry
        :meth:`~darts.models.output.Output.well_output_to_vtp` writes.
        """
        super().set_output(*args, **kwargs)
        self.output.wells = self.wells

    def after_converged_timestep(self):
        """
        Store the pipe states of the converged timestep, then run
        :meth:`DartsModel.after_converged_timestep`.

        A derived model that overrides this method must call
        ``super().after_converged_timestep()``.
        """
        self.accept_pipe_states()
        super().after_converged_timestep()

    def assemble_dfm_linear_system(self, dt: float, t: float, iter_counter: int):
        """
        Assemble the linear system of one Newton iteration with DFM wells.

        prepare_assembly checks well constraints, updates wellhead states if needed,
        and evaluates the operators at the current state and their derivatives;
        :meth:`update_dfm_well_vels_and_ders` then evaluates native DFM velocities and their
        derivatives. ``finish_assembly`` assembles conservative transport, followed
        by native equipment shaft-work residuals and endpoint derivatives.

        :param dt: Timestep size [day]
        :param t: Simulation time at the start of the timestep [day]
        :param iter_counter: Newton iteration within the timestep, starting from 0
        """
        engine = self.physics.engine
        # A failed interpolation leaves the previous linear system, as assemble_linear_system does
        if engine.prepare_assembly(dt) < 0:
            return
        self.update_dfm_well_vels_and_ders(dt, t, iter_counter)
        engine.finish_assembly(dt)
        for well in self.reservoir.wells:
            if well.ms_type == ms_well.MS_Type.DFM:
                self.wells[well.name].apply_equipment_energy(engine, well, dt)
        if self.pipe_network is not None:
            self.pipe_network.apply_equipment_energy(dt)

    def update_dfm_well_vels_and_ders(self, dt: float, t: float, iter_counter: int):
        """
        Evaluate the phase velocities and their derivatives in every DFM well and pass
        them to the engine.

        :meth:`assemble_dfm_linear_system` calls this method in each assembly, after the
        engine has evaluated the operators of the current state.

        :param dt: Timestep size [day]
        :param t: Simulation time at the start of the timestep [day]
        :param iter_counter: Newton iteration within the timestep, starting from 0
        """
        assembly_timer = self.timer.node["simulation"].node["jacobian assembly"]
        dfm_timer = assembly_timer.node["eval_dfm_vels_and_ders"]
        assembly_timer.start()
        dfm_timer.start()
        try:
            if self.pipe_network is not None:
                self.pipe_network.prepare(iter_counter)
            for w in self.reservoir.wells:
                if w.ms_type == ms_well.MS_Type.DFM:
                    self.wells[w.name].update_native(
                        self.physics.engine, w, dt, t, iter_counter
                    )
            if self.pipe_network is not None:
                self.pipe_network.evaluate(dt, t, iter_counter)
        finally:
            dfm_timer.stop()
            assembly_timer.stop()

    def accept_pipe_states(self):
        """
        Store the current state of every DFM pipe as its accepted state.

        The velocity evaluation of the next timestep starts from the accepted state, so
        this method must run after a timestep converges and never after a failed
        attempt; :meth:`after_converged_timestep` calls it.
        """
        if not self.has_dfm_well:
            return

        for w in self.reservoir.wells:
            if w.ms_type == ms_well.MS_Type.DFM:
                self.wells[w.name].accept_pipe_state()
        if self.pipe_network is not None:
            self.pipe_network.accept()

    def apply_rhs_flux(self, dt: float, t: float):
        """
        Apply custom model sources and explicitly enabled native pipe injections.
        """
        super().apply_rhs_flux(dt, t)
        for well in self.reservoir.wells:
            if well.ms_type == ms_well.MS_Type.DFM:
                self.wells[well.name].apply_prescribed_injections(
                    self.physics.engine, dt, t
                )
