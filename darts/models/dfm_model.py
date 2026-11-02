import copy
import warnings

import numpy as np

from darts.engines import index_vector, ms_well, timer_node
from darts.models.darts_model import DartsModel


class DFMWellModel(DartsModel):
    """
    Base class for models with drift-flux model (DFM) wells.

    In a DFM well (``ms_well.MS_Type.DFM``), the phase velocities at the segment
    interfaces come from a drift-flux model, one :class:`~darts.pipes.pipe.Pipe` per DFM
    well. The Newton solver assembles the linear system through
    :meth:`assemble_dfm_linear_system`: the engine evaluates a native pipe in C++ inside
    its assembly, and a pipe evaluated in Python passes its velocities and their
    derivatives after the engine has evaluated the operators of the current state, before
    it assembles the Jacobian and residual. When a timestep converges, the Newton solver
    evaluates the accepted segment properties of each pipe
    (:meth:`stage_dfm_accept`) before the engine commits the timestep, so that a
    failure there fails it, and then stores the state of each pipe
    (:meth:`accept_pipe_states`), from which the next timestep starts.
    :meth:`DartsModel.init` raises ``TypeError`` for a model with DFM wells that does
    not derive from this class.

    A derived model adds its DFM wells in :meth:`set_wells` and stores the pipe of each
    of them in :attr:`wells` under the well name::

        def set_wells(self):
            self.wells = {"I1": Pipe("I1", geometry, self.physics, self.reservoir, ic)}
            self.reservoir.add_well("I1", ms_well.MS_Type.DFM, well_geometry=geometry)

    A source of mass and energy that holds for a timestep attempt is declared in
    :meth:`dfm_sources`, a linear IPR between a well segment and a reservoir cell by
    creating a :class:`~darts.pipes.linear_dfm_well_ipr.LinearDFMWellIPR` in
    :meth:`set_wells`, and the semi-analytical lateral heat of a well by creating a
    :class:`~darts.pipes.add_lateral_heat_exchange.SemiAnalyticalWellLateralHeatTransferAssembler`
    there.

    DFM wells run only on the CPU platform, with the TPFA discretization and without
    the adjoint method. To combine DFM wells with live plots, list
    :class:`~darts.pipes.viz.plot_live.DartsModelWithLivePlots` first among the base
    classes: ``class Model(DartsModelWithLivePlots, DFMWellModel)``.

    :ivar wells: Pipe of each DFM well, keyed by well name
    :ivar dfm_iprs: Linear IPRs whose connections each :meth:`reset` registers with the engine
    :ivar dfm_heat: Lateral heat assemblers of the wells whose heat each :meth:`reset` enables
    :ivar dfm_history: Run record of each DFM well, keyed by well name: the time [day], the
        ``ms_well.phases_vels`` [m/day] and the ``ms_well.dfm.level`` of every timestep
        accepted since the last :meth:`reset`, which
        :func:`~darts.pipes.save_results.save_dfm_well_props` writes
    """

    def __init__(self):
        """
        Initialize the model and the timer of the DFM velocity evaluation.
        """
        super().__init__()
        self.wells = {}
        self.dfm_iprs = []
        self.dfm_heat = []
        nodes = self.timer.node["simulation"].node
        nodes["dfm_well_velocity_calculation"] = timer_node()
        # the map stores a copy of the assigned node, so the tree's node is looked up
        self._dfm_timer = nodes["dfm_well_velocity_calculation"]

    def init(self, discr_type: str = "tpfa", platform: str = "cpu", *args, **kwargs):
        """
        Initialize the model as :meth:`DartsModel.init` does, which takes the same
        arguments.

        :param discr_type: Discretization type; must be ``'tpfa'``, the only one with
            DFM wells
        :param platform: Platform; must be ``'cpu'``, the only one with DFM wells
        :raises ValueError: If ``platform`` is not ``'cpu'`` or ``discr_type`` is not
            ``'tpfa'``
        """
        if platform != "cpu":
            raise ValueError(
                f"DFM wells run only on the CPU platform, not on platform={platform!r}."
            )
        if discr_type != "tpfa":
            raise ValueError(
                f"DFM wells need the TPFA discretization, not discr_type={discr_type!r}."
            )
        super().init(discr_type, platform, *args, **kwargs)

    def _set_dense_dfm_wells(self):
        """
        Flag a DFM well dense (``w.dfm.dense``) if its pipe evaluates the momentum flux
        at the current state (POL_ACCEL), before :meth:`DartsModel.init` builds the
        mesh: its Jacobian block then couples every pair of its segments. A well flagged
        dense before stays dense.

        :raises ValueError: If a dense DFM well has more than 100 segments
        """
        from darts.pipes.pipe import POL_ACCEL

        for w in self._dfm_wells():
            policy = self.wells[w.name].momentum_policy
            w.dfm.dense = w.dfm.dense or bool(policy & POL_ACCEL)
            if w.dfm.dense and w.num_segments > 100:
                raise ValueError(
                    f"DFM well {w.name} has {w.num_segments} segments; a dense DFM "
                    "well (fully implicit momentum) has at most 100."
                )

    def reset(self):
        """
        Register the connections of :attr:`dfm_iprs` with the engine, initialize it as
        :meth:`DartsModel.reset` does, enable the heat of the wells of :attr:`dfm_heat`,
        clear the state of every DFM pipe and the run record, and bind every pipe to its
        well (:meth:`~darts.pipes.pipe.Pipe.bind_engine`): after
        :meth:`load_restart_data`, the pipes start from rest unless :meth:`set_dfm_state`
        restores them.

        :raises TypeError: If the model has a DFM well and its engine is not a TPFA super
            engine (``engine_super_cpu*`` or ``engine_super_gpu*``): other engines, such
            as the MPFA and mechanics engines, would run the well without its drift-flux
            velocities. If its class defines :meth:`dfm_sources` and it has no DFM well:
            the Newton solver would never call it
        """
        engine = type(self.physics.engine).__name__
        if not engine.startswith(("engine_super_cpu", "engine_super_gpu")) and any(
            w.ms_type == ms_well.MS_Type.DFM for w in self.reservoir.wells
        ):
            raise TypeError(f"DFM wells need a TPFA super engine, not {engine}.")
        if (
            not self._dfm_wells()
            and not self._keeps_set_rhs_flux()
            and type(self).dfm_sources is not DFMWellModel.dfm_sources
        ):
            raise TypeError(
                f"{type(self).__name__} has no DFM well, so its dfm_sources would never "
                "run: use set_rhs_flux."
            )
        self.physics.engine.clear_dfm_iprs()
        for ipr in self.dfm_iprs:
            ipr.register()
        super().reset()
        for heat in self.dfm_heat:
            heat.well.dfm.enable_heat()
        # an inherited dfm_sources is what an overriding set_rhs_flux replaces
        if self._keeps_set_rhs_flux() and "dfm_sources" in vars(type(self)):
            warnings.warn(
                f"{type(self).__name__} keeps set_rhs_flux, so its dfm_sources are "
                "not used.",
                stacklevel=2,
            )
        self._dfm_accept_epoch = self.physics.engine.n_accepted_steps
        self._dfm_staged = None
        self._dfm_src_blocks = self._dfm_src = None
        self._dfm_registered = self._dfm_terms()
        self.dfm_history = {}
        pipes = [(w, self.wells[w.name]) for w in self._dfm_wells()]
        for w, pipe in pipes:
            pipe.reset()
            pipe.bind_engine(w)
        self._dfm_native_pipes = [(w, p) for w, p in pipes if p.backend == "native"]
        self._dfm_python_pipes = [(w, p) for w, p in pipes if p.backend != "native"]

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
        Store the pipe states of the converged timestep unless the Newton solver did,
        then run :meth:`DartsModel.after_converged_timestep`.

        A derived model that overrides this method must call
        ``super().after_converged_timestep()``.
        """
        self.accept_pipe_states()
        super().after_converged_timestep()

    def dfm_sources(self, t: float):
        """
        Source rates of a timestep attempt, which do not depend on the Newton iterate. It
        is called once per attempt, after every pipe has updated the rates of its
        ``source_sinks``, and the engine adds ``rates * dt`` to the residual at every
        Newton iteration of the attempt. The blocks of the first call hold until the next
        :meth:`reset`, which may change the blocks but not their number once it is
        non-zero; a source that starts later declares zero rates from the first attempt.
        A source on the head block of a well with a control other than NONE is skipped,
        with one warning, since the control equations replace the rows of that block.

        A model that overrides ``set_rhs_flux`` keeps that path: this method is not
        called, so that no source counts twice, and a class that defines both is warned.

        :param t: Simulation time at the start of the timestep [day]
        :return: List of (block, rates) with the rate of every engine variable, in
            kmol/day per component and kJ/day of energy, with the sign of
            ``set_rhs_flux``: negative for an inflow
        """
        return []

    def assemble_dfm_linear_system(self, dt: float, t: float, iter_counter: int):
        """
        Assemble the linear system of one Newton iteration with the DFM well velocities
        of the current state. No DFM Python runs inside a GIL-released engine call.

        The engine first updates the injector wellheads and evaluates the operators at
        the current state. At iteration 0 the native pipes then evaluate the lagged terms
        of the attempt (:meth:`begin_dfm_attempt`), and the pipes evaluated in Python
        pass their velocities and derivatives, which use these operators, at every
        iteration (:meth:`_fill_python_pipes`), and the sources and heat conductances of
        the attempt are written (:meth:`_write_attempt_inputs`), before the engine
        evaluates the native pipes and assembles. Without pipes evaluated in Python,
        iterations from 1 on are one ``engine.assemble_linear_system`` call. At iteration
        0, a converged timestep that no Newton solver accepted is accepted first.

        :param dt: Timestep size [day]
        :param t: Simulation time at the start of the timestep [day]
        :param iter_counter: Newton iteration within the timestep, starting from 0
        :return: 0, or the negative status of the engine call that failed, on which the
            Newton solver cuts the timestep: -1 for a failed interpolation, which skips
            the assembly, -2 for a DFM well that was not begun in this attempt, whose
            velocities are not finite or whose implicit momentum evaluation failed
            without ``momentum_fallback``
        """
        engine = self.physics.engine
        if iter_counter > 0 and not self._dfm_python_pipes:
            return engine.assemble_linear_system(dt)
        if iter_counter == 0:
            self.accept_pipe_states()
        rc = engine.prepare_assembly(dt)
        if rc == 0:
            if iter_counter == 0:
                self.begin_dfm_attempt(dt, t)
            self._fill_python_pipes(dt, t, iter_counter)
            if iter_counter == 0:
                self._write_attempt_inputs(dt, t)
            rc = engine.finish_assembly(dt)
        return rc

    def commit_dfm_iterate(self):
        """
        Commit the flow direction at every interface of the native DFM wells after an
        assembly of the Newton loop. Under the implicit momentum presets, an interface whose
        flow reverses against the committed direction takes the secant friction slope in
        its derivatives, which keeps the Newton iterates from overshooting through zero
        flow; the Newton solver commits after every main iteration, never after a
        line-search trial or a finite-difference evaluation.
        """
        self.physics.engine.commit_dfm_iterate()

    def begin_dfm_attempt(self, dt: float, t: float):
        """
        Evaluate the lagged terms of the timestep attempt of every native pipe into the
        ``dfm.lag`` rows of its well (:meth:`~darts.pipes.pipe.Pipe.begin_attempt`); the
        pipes evaluated in Python begin inside their evaluation.

        :param dt: Timestep size [day]
        :param t: Simulation time at the start of the timestep [day]
        """
        if not self._dfm_native_pipes:
            return
        self._dfm_timer.start()
        for w, pipe in self._dfm_native_pipes:
            pipe.begin_attempt(self._well_states(w)[0], dt, t)
        self._dfm_timer.stop()

    def _fill_python_pipes(
        self, dt: float, t: float, iter_counter: int, in_assembly: bool = True
    ):
        """Evaluate the velocities and derivatives of the pipes evaluated in Python, with
        the operators of the assembly or, unless in_assembly, the well operators at
        ``engine.X``, and copy them into their wells."""
        if not self._dfm_python_pipes:
            return
        self._dfm_timer.start()
        for w, pipe in self._dfm_python_pipes:
            pipe._in_assembly = in_assembly
            try:
                vels, ders = pipe.eval_phase_vels_and_ders(
                    *self._well_states(w), dt, t, iter_counter
                )
            finally:
                pipe._in_assembly = False
            w.phases_vels = vels
            w.phases_vels_ders = ders
        self._dfm_timer.stop()

    def _keeps_set_rhs_flux(self):
        """Whether the sources of the model stay in an override of ``set_rhs_flux``."""
        return type(self).set_rhs_flux is not DartsModel.set_rhs_flux

    def _dfm_terms(self):
        """What a reset registers: the linear IPRs with their connections, and the
        lateral heat."""
        return [(ipr, *ipr.connections) for ipr in self.dfm_iprs], self.dfm_heat.copy()

    def _write_attempt_inputs(self, dt: float, t: float):
        """Write the heat conductances of :attr:`dfm_heat` into their wells and, unless the
        model keeps ``set_rhs_flux``, its sources into the engine, after every pipe has
        begun its attempt. Raises ``RuntimeError`` if :attr:`dfm_iprs`, their connections
        or :attr:`dfm_heat` changed after the last :meth:`reset`, since only a reset
        registers them."""
        if self._dfm_terms() != self._dfm_registered:
            raise RuntimeError(
                "dfm_iprs, their connections or dfm_heat changed after the last reset, "
                "which registers them with the engine: create a LinearDFMWellIPR or "
                "lateral heat assembler in set_wells, or call reset, which restarts the "
                "run."
            )
        self._dfm_timer.start()
        for heat in self.dfm_heat:
            heat.write_attempt_inputs(dt, t)
        if not self._keeps_set_rhs_flux():
            self._write_sources(t)
        self._dfm_timer.stop()

    def _write_sources(self, t: float):
        """Write the rates of :meth:`dfm_sources` into ``engine.dfm_src``; the first call
        after a reset fixes the source blocks."""
        sources = list(self.dfm_sources(t))
        blocks = [block for block, _ in sources]
        if self._dfm_src_blocks is None:
            self.physics.engine.set_dfm_source_blocks(index_vector(blocks))
            self._dfm_src_blocks, self._dfm_src = blocks, self.physics.engine.dfm_src
        if blocks != self._dfm_src_blocks:
            raise ValueError(
                f"dfm_sources returned the blocks {blocks} instead of "
                f"{self._dfm_src_blocks}, which hold until the next reset; a number "
                "that is not zero also holds after it."
            )
        for k, (_, rates) in enumerate(sources):
            self._dfm_src[k] = rates

    def update_dfm_well_vels_and_ders(self, dt: float, t: float, iter_counter: int):
        """
        Deprecated: a Newton loop calls :meth:`assemble_dfm_linear_system`. Begin the
        attempt of the native pipes at iteration 0 and evaluate the pipes evaluated in
        Python at ``engine.X``, the 'python' backend with the well operators at that
        state; a 'legacy' pipe takes the operator derivatives of the last assembly. Then
        write the sources and heat conductances of the attempt at iteration 0.

        :param dt: Timestep size [day]
        :param t: Simulation time at the start of the timestep [day]
        :param iter_counter: Newton iteration within the timestep, starting from 0
        """
        warnings.warn(
            "update_dfm_well_vels_and_ders is deprecated; assemble with "
            "DFMWellModel.assemble_dfm_linear_system",
            DeprecationWarning,
            stacklevel=2,
        )
        if iter_counter == 0:
            self.begin_dfm_attempt(dt, t)
        self._fill_python_pipes(dt, t, iter_counter, in_assembly=False)
        if iter_counter == 0:
            self._write_attempt_inputs(dt, t)

    def stage_dfm_accept(self):
        """
        Evaluate the accepted segment properties of every DFM pipe at the converged
        state, before the engine commits it with ``post_newtonloop``; the Newton solver
        calls it, and a ``RecoverableEvaluationError`` fails the timestep.
        """
        self._dfm_timer.start()
        staged = self._stage_pipe_states()
        self._dfm_timer.stop()
        self._dfm_staged = (self.physics.engine.n_accepted_steps + 1, staged)

    def accept_pipe_states(self):
        """
        Store the accepted state of every DFM pipe once per timestep the engine accepts,
        from which the next timestep starts, and record its velocities in
        :attr:`dfm_history`; a no-op until the engine accepts another one, so it never
        stores a failed attempt.

        The Newton solver calls it after ``post_newtonloop`` with the properties of
        :meth:`stage_dfm_accept`. :meth:`after_converged_timestep` and iteration 0 of
        :meth:`assemble_dfm_linear_system` call it for timesteps that converged in
        another Newton loop, while ``engine.X`` still holds their state.
        """
        epoch = self.physics.engine.n_accepted_steps
        if epoch == self._dfm_accept_epoch:
            return
        self._dfm_timer.start()
        tag, staged = self._dfm_staged or (None, None)
        if tag != epoch:
            staged = self._stage_pipe_states()
        t = self.physics.engine.t
        for w in self._dfm_wells():
            self.wells[w.name].accept(staged[w.name])
            record = (t, np.array(w.phases_vels), w.dfm.level)
            self.dfm_history.setdefault(w.name, []).append(record)
        self._dfm_timer.stop()
        self._dfm_accept_epoch, self._dfm_staged = epoch, None

    def get_dfm_state(self):
        """
        Return the accepted state of every DFM pipe, the blocks of its well and the
        simulation time, for :meth:`set_dfm_state`; without the run record, so the
        output of a restarted run evaluates the velocities of the steps before the
        restart again.

        :return: Picklable dict
        """
        pipes, blocks = {}, {}
        for w in self._dfm_wells():
            pipe = self.wells[w.name]
            pipes[w.name] = (pipe._accepted_pipe_state, pipe.is_first_first_iter)
            blocks[w.name] = self._x_view(w).ravel()
        return copy.deepcopy(dict(t=self.physics.engine.t, pipes=pipes, blocks=blocks))

    def set_dfm_state(self, state):
        """
        Restore the DFM pipe states of :meth:`get_dfm_state`, typically after
        :meth:`load_restart_data` restarted the model at the time of the state, so that
        the next timestep starts from them as in a continuous run. The DFM well blocks
        must restart from the state too, which load_restart_data does not restore: set
        ``w.init_state = value_vector(state["blocks"][w.name])`` for every DFM well
        ``w`` before calling it.

        :param state: Dict returned by :meth:`get_dfm_state`
        :raises ValueError: If the state belongs to another time than ``engine.t``, or
            the blocks of a DFM well differ from those of the state
        """
        t = self.physics.engine.t
        if state["t"] != t:
            raise ValueError(
                f"The DFM state of t = {state['t']} does not match engine.t = {t}."
            )
        for w in self._dfm_wells():
            saved = state["blocks"][w.name].view(np.uint64)
            if not np.array_equal(self._x_view(w).ravel().view(np.uint64), saved):
                raise ValueError(
                    f"The blocks of DFM well {w.name} differ from the state: "
                    "load_restart_data restores only the reservoir blocks, so set the "
                    "init_state of the DFM wells to state['blocks'] before calling it."
                )
        for name, (accepted, first) in copy.deepcopy(state["pipes"]).items():
            pipe = self.wells[name]
            pipe._accepted_pipe_state, pipe.is_first_first_iter = accepted, first
        self._dfm_accept_epoch = self.physics.engine.n_accepted_steps
        self._dfm_staged = None

    def _stage_pipe_states(self):
        """Segment properties of every DFM pipe at the current state, keyed by well name."""
        return {
            w.name: self.wells[w.name].stage_accept(self._x_view(w))
            for w in self._dfm_wells()
        }

    def _dfm_wells(self):
        """The DFM wells, in the order of ``reservoir.wells``."""
        return [w for w in self.reservoir.wells if w.ms_type == ms_well.MS_Type.DFM]

    def _well_states(self, w):
        """Flat views of ``engine.Xn`` and ``engine.X`` over the blocks of well w."""
        n_vars, e, a = self.physics.n_vars, self.physics.engine, w.well_head_idx
        rows = slice(a * n_vars, (a + w.num_segments) * n_vars)
        return np.asarray(e.Xn)[rows], np.asarray(e.X)[rows]

    def _x_view(self, w):
        """The (num_segments, n_vars) view of ``engine.X`` over the blocks of well w."""
        n_vars, a = self.physics.n_vars, w.well_head_idx
        X = np.asarray(self.physics.engine.X)
        return X[a * n_vars : (a + w.num_segments) * n_vars].reshape(-1, n_vars)
