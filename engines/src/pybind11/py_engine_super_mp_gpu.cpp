#ifdef PYBIND11_ENABLED
#include <pybind11/pybind11.h>
#include "py_globals.h"
#include <pybind11/stl.h>

namespace py = pybind11;
#include "engine_super_mp_gpu.hpp"
#include "conn_mesh.h"
#include "py_engine_gpu_tools.h"

template <uint8_t NC, uint8_t NP, bool THERMAL>
struct engine_super_mp_gpu_exposer
{
  static void expose(py::module &m)
  {
    using engine = engine_super_mp_gpu<NC, NP, THERMAL>;
    std::string short_name = "engine_super_mp_gpu" + std::to_string(NC) + "_" + std::to_string(NP) + (THERMAL ? "_t" : "");
    std::string long_name = std::string(THERMAL ? "Non-isothermal " : "Isothermal ") + "GPU simulator engine for " +
                            std::to_string(NC) + " components and " + std::to_string(NP) +
                            " phases with the multi-point flux approximation";
    def_gpu_state_accessors(py::class_<engine, engine_base>(m, short_name.c_str(), long_name.c_str()))
      .def(py::init<>())
      .def("init", (int (engine::*)(conn_mesh *, std::vector<ms_well *> &, std::vector<operator_set_gradient_evaluator_iface *> &,
                                    operator_set_gradient_evaluator_iface *, sim_params *, timer_node *)) &engine::init,
           "Initialize simulator by mesh, tables and wells", py::keep_alive<1, 6>())
      .def_readonly("weno_geometry_fallback_count", &engine::weno_geometry_fallback_count)
      .def_readonly("weno_bound_fallback_count", &engine::weno_bound_fallback_count)
      .def("jacobian_snapshot", [](engine &self) { return gpu_jacobian_snapshot(self); },
           "Copies of the Jacobian structure (rows, cols, diag) and of its assembled device values, for tests")
      .def("upload_X", &engine::upload_X, "Copy the host unknowns X to the device")
      .def_property_readonly_static("NC", [](py::object) { return engine::NC_; });
  }
};

void pybind_engine_super_mp_gpu(py::module &m)
{
  recursive_exposer_nc_np_t<engine_super_mp_gpu_exposer, py::module, 2, MAX_NC, 1, false> re;
  re.expose(m);

  recursive_exposer_nc_np_t<engine_super_mp_gpu_exposer, py::module, 2, MAX_NC, 2, false> re1;
  re1.expose(m);

  recursive_exposer_nc_np_t<engine_super_mp_gpu_exposer, py::module, 2, MAX_NC, 3, false> re2;
  re2.expose(m);

  recursive_exposer_nc_np_t<engine_super_mp_gpu_exposer, py::module, 1, MAX_NC, 1, true> re3;
  re3.expose(m);

  recursive_exposer_nc_np_t<engine_super_mp_gpu_exposer, py::module, 1, MAX_NC, 2, true> re4;
  re4.expose(m);

  recursive_exposer_nc_np_t<engine_super_mp_gpu_exposer, py::module, 2, MAX_NC, 3, true> re5;
  re5.expose(m);
}

#endif // PYBIND11_ENABLED
