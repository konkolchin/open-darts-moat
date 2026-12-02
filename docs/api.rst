Engines
#######

.. automodule:: darts.engines
   :members: conn_mesh, engine_base, sim_params, ms_well, timer_node, pm_discretizer,
     engine_super_cpu1_1_t, engine_super_cpu2_1, engine_super_mp_cpu2_1, engine_super_elastic_cpu1_2,
     operator_set_evaluator_iface, operator_set_gradient_evaluator_iface, property_evaluator_iface
   :show-inheritance:

Linear Solvers
##############

The :mod:`darts.linear_solvers` package selects and configures the open-source linear
solvers through typed, documented specification classes. ``spec.build(block_size)``
produces a configured C++ solver through the solver registry -- the single,
enum-free way to choose a linear solver from Python. An
:class:`~darts.linear_solvers.adaptive.AdaptiveSolverSpec` additionally switches the
solver mid-run according to a policy.

Solver specifications
*********************

.. automodule:: darts.linear_solvers.specs
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Python-resident solvers (PETSc / Pardiso)
*****************************************

.. automodule:: darts.linear_solvers.python_solvers
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Adaptive solver switching
*************************

.. automodule:: darts.linear_solvers.adaptive
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

MGR configuration enums
***********************

.. automodule:: darts.linear_solvers.enums
   :members:
   :undoc-members:
   :show-inheritance:

Physics
#######

.. autoclass:: darts.physics.base.physics.PhysicsBase
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Chemistry
**********

.. autoclass:: darts.physics.chemistry.physics.ElementBasedReactiveFlow
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Poromechanics
**************

.. autoclass:: darts.physics.mech.poroelasticity.Poroelasticity
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Properties
***********

.. automodule:: darts.physics.base.property_container
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Properties Black Oil
====================

.. automodule:: darts.physics.properties.black_oil
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Basic Properties
=================

.. automodule:: darts.physics.properties.basic
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Conductivity Properties
========================

.. automodule:: darts.physics.properties.conductivity
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Enthalpy Properties
====================

.. automodule:: darts.physics.properties.enthalpy
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Density Properties
====================

.. automodule:: darts.physics.properties.density
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Viscosity Properties
=====================

.. automodule:: darts.physics.properties.viscosity
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Kinetics Properties
===================

.. automodule:: darts.physics.properties.kinetics
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Operators
*********

.. automodule:: darts.physics.base.operator_evaluator
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Models
######

.. autoclass:: darts.models.darts_model.DartsModel
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: darts.models.dfm_pipe_model.DFMPipeModel
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

.. automodule:: darts.models.well_controls
   :members:

Output
######
.. autoclass:: darts.models.output.Output
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Input data
##########

.. autoclass:: darts.input.input_data.WellData
   :members:

Well controls from data files
#############################

See :doc:`technical_reference/well_controls`.

.. automodule:: darts.tools.well_rates
   :members:

.. automodule:: darts.tools.ecl_schedule
   :members: read_well_controls

Reservoirs
##########

.. autoclass:: darts.reservoirs.reservoir_base.ReservoirBase
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: darts.reservoirs.struct_reservoir.StructReservoir
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: darts.reservoirs.unstruct_reservoir.UnstructReservoir
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: darts.reservoirs.cpg_reservoir.CPG_Reservoir
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Mesh
****

Structured Discretizer
======================

.. automodule:: darts.reservoirs.mesh.struct_discretizer

.. autoclass:: StructDiscretizer
   :members:
   :special-members: __init__

Unstructured Discretizer
========================

.. automodule:: darts.reservoirs.mesh.unstruct_discretizer

.. autoclass:: UnstructDiscretizer
   :members:
   :special-members: __init__

.. _api-wells:

Wells
#####

The :mod:`darts.wells` package builds EPM and DFM wells along arbitrary trajectories; see
:doc:`technical_reference/well_traj`.

Building wells
**************

.. autofunction:: darts.wells.add_trajectory_well

.. autofunction:: darts.wells.add_trajectory_wells

.. autofunction:: darts.wells.build_well_geometry

.. autofunction:: darts.wells.segments.well_segments

.. autofunction:: darts.wells.write_well

.. autofunction:: darts.wells.set_connection_factors

.. autoclass:: darts.wells.WellGeometry
   :members:

Trajectories
************

.. autoclass:: darts.wells.Trajectory
   :members:

.. autoclass:: darts.wells.Branch
   :members:

.. autofunction:: darts.wells.path_through_cells

Completions and options
***********************

.. autoclass:: darts.wells.Completion

.. autoclass:: darts.wells.SegmentRules

.. autoclass:: darts.wells.WIOptions

Thermal properties
******************

.. autoclass:: darts.wells.EarthProfile

.. autofunction:: darts.wells.earth_thermal_props

.. autofunction:: darts.wells.radial_resistance

Mesh views
**********

.. autofunction:: darts.wells.mesh_view

.. autofunction:: darts.wells.release

.. autoclass:: darts.wells.MeshView
   :members:
