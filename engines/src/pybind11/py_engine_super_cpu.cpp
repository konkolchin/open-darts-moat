#ifdef PYBIND11_ENABLED
#include <pybind11/pybind11.h>
#include "py_globals.h"
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

namespace py = pybind11;
#include "engine_super_cpu.hpp"
#include "conn_mesh.h"


template <uint8_t NC, uint8_t NP, bool THERMAL>
struct engine_super_exposer
{
	static void expose(py::module &m)
	{
    std::string short_name, long_name;
    short_name = "engine_super_cpu" + std::to_string(NC) + "_" + std::to_string(NP);
    if (THERMAL)
    {
      long_name = "Isothermal ";
      short_name += "_t";
    }
    else
    {
      long_name = "Non-isothermal ";
    }
    long_name += "CPU simulator engine for " + std::to_string(NC) + " components and " + std::to_string(NP) + " phases with diffusion and kinetic reaction";
    py::class_<engine_super_cpu<NC, NP, THERMAL>, engine_base>(m, short_name.c_str(), long_name.c_str())   \
        .def(py::init<>()) \
        .def_readwrite("flux_scheme", &engine_super_cpu<NC, NP, THERMAL>::flux_scheme) \
        .def_readwrite("ihu_smoothing", &engine_super_cpu<NC, NP, THERMAL>::ihu_smoothing) \
        .def_readwrite("ihu_reference_density", &engine_super_cpu<NC, NP, THERMAL>::ihu_reference_density) \
        .def_readwrite("chu_smoothing", &engine_super_cpu<NC, NP, THERMAL>::chu_smoothing) \
        .def("init", (int (engine_super_cpu<NC, NP, THERMAL>::*)(conn_mesh*, std::vector<ms_well*> &, std::vector<operator_set_gradient_evaluator_iface*> &, operator_set_gradient_evaluator_iface*, sim_params*, timer_node*)) & engine_super_cpu<NC, NP, THERMAL>::init, "Initialize simulator by mesh, tables and wells", py::keep_alive<1, 6>());
	}
};


void pybind_engine_super_cpu(py::module &m)
{
  m.def("_evaluate_ihu_face", [](py::array_t<value_t, py::array::c_style | py::array::forcecast> oi,
                               py::array_t<value_t, py::array::c_style | py::array::forcecast> oj,
                               py::array_t<value_t, py::array::c_style | py::array::forcecast> di,
                               py::array_t<value_t, py::array::c_style | py::array::forcecast> dj,
                               value_t pi, value_t pj, value_t tran, value_t gravity,
                               value_t gamma, value_t reference_density) {
      using E = engine_super_cpu<3, 2, false>;
      if (oi.size() != E::N_OPS || oj.size() != E::N_OPS
          || di.size() != E::N_OPS * E::N_VARS || dj.size() != E::N_OPS * E::N_VARS)
          throw std::invalid_argument("Expected three-component, two-phase super-engine operators and derivatives");
      value_t flux[2][3], deri[3][3], derj[3][3], phase_flux[2];
      ihu_face_flux<E, sim_params::GRAV_DENSITY_MEAN>(oi.data(), oj.data(), di.data(), dj.data(), pi, pj, tran,
                                                       gravity, 0.0, 0.0, gamma, reference_density, flux, deri, derj,
                                                       phase_flux);
      py::array_t<value_t> f({2, 3}), a({3, 3}), b({3, 3});
      py::array_t<value_t> q(std::vector<py::ssize_t>{2}, std::vector<py::ssize_t>{sizeof(value_t)});
      std::memcpy(f.mutable_data(), flux, sizeof(flux));
      std::memcpy(a.mutable_data(), deri, sizeof(deri));
      std::memcpy(b.mutable_data(), derj, sizeof(derj));
      std::copy(phase_flux, phase_flux + 2, q.mutable_data());
      return py::make_tuple(f, a, b, q);
  });
  // component hybrid upwinding flux of one face (component_flux.hpp) for tests: 3 components, 2 phases,
  // isothermal; mode: 0 'chu_t', 1 'chu_x'
  m.def("_evaluate_component_face", [](py::array_t<value_t, py::array::c_style | py::array::forcecast> oi,
                                     py::array_t<value_t, py::array::c_style | py::array::forcecast> oj,
                                     py::array_t<value_t, py::array::c_style | py::array::forcecast> di,
                                     py::array_t<value_t, py::array::c_style | py::array::forcecast> dj,
                                     value_t pi, value_t pj, value_t tran, value_t gravity, int mode, value_t gamma) {
      using E = engine_super_cpu<3, 2, false>;
      if (oi.size() != E::N_OPS || oj.size() != E::N_OPS
          || di.size() != E::N_OPS * E::N_VARS || dj.size() != E::N_OPS * E::N_VARS)
          throw std::invalid_argument("Expected three-component, two-phase super-engine operators and derivatives");
      value_t flux[2][3], deri[3][3], derj[3][3], phase_flux[2];
      component_face_flux<E, sim_params::GRAV_DENSITY_MEAN>(oi.data(), oj.data(), di.data(), dj.data(), pi, pj, tran,
                                                             gravity, 0.0, 0.0, mode, gamma, 1000.0, flux, deri, derj,
                                                             phase_flux);
      py::array_t<value_t> f({2, 3}), a({3, 3}), b({3, 3});
      py::array_t<value_t> q(std::vector<py::ssize_t>{2}, std::vector<py::ssize_t>{sizeof(value_t)});
      std::memcpy(f.mutable_data(), flux, sizeof(flux));
      std::memcpy(a.mutable_data(), deri, sizeof(deri));
      std::memcpy(b.mutable_data(), derj, sizeof(derj));
      std::copy(phase_flux, phase_flux + 2, q.mutable_data());
      return py::make_tuple(f, a, b, q);
  });
  // the same for the thermal engine: 2 components and the energy row, 2 phases; spe: potential energy factors
  m.def("_evaluate_component_face_thermal", [](py::array_t<value_t, py::array::c_style | py::array::forcecast> oi,
                                             py::array_t<value_t, py::array::c_style | py::array::forcecast> oj,
                                             py::array_t<value_t, py::array::c_style | py::array::forcecast> di,
                                             py::array_t<value_t, py::array::c_style | py::array::forcecast> dj,
                                             value_t pi, value_t pj, value_t tran, value_t gravity, int mode, value_t gamma,
                                             value_t spe_i, value_t spe_j) {
      using E = engine_super_cpu<2, 2, true>;
      if (oi.size() != E::N_OPS || oj.size() != E::N_OPS
          || di.size() != E::N_OPS * E::N_VARS || dj.size() != E::N_OPS * E::N_VARS)
          throw std::invalid_argument("Expected two-component, two-phase thermal super-engine operators and derivatives");
      value_t flux[2][3], deri[3][3], derj[3][3], phase_flux[2];
      component_face_flux<E, sim_params::GRAV_DENSITY_MEAN>(oi.data(), oj.data(), di.data(), dj.data(), pi, pj, tran,
                                                             gravity, spe_i, spe_j, mode, gamma, 1000.0, flux, deri, derj,
                                                             phase_flux);
      py::array_t<value_t> f({2, 3}), a({3, 3}), b({3, 3});
      py::array_t<value_t> q(std::vector<py::ssize_t>{2}, std::vector<py::ssize_t>{sizeof(value_t)});
      std::memcpy(f.mutable_data(), flux, sizeof(flux));
      std::memcpy(a.mutable_data(), deri, sizeof(deri));
      std::memcpy(b.mutable_data(), derj, sizeof(derj));
      std::copy(phase_flux, phase_flux + 2, q.mutable_data());
      return py::make_tuple(f, a, b, q);
  });
  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 1, MAX_NC, 1, false> re;
  re.expose(m);

  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 2, MAX_NC, 2, false> re1;
  re1.expose(m);

  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 2, MAX_NC, 3, false> re2;
  re2.expose(m);

  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 1, MAX_NC, 1, true> re3;
  re3.expose(m);

  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 1, MAX_NC, 2, true> re4;
  re4.expose(m);

  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 2, MAX_NC, 3, true> re5;
  re5.expose(m);

  // necessary for models containing 4 phases, e.g., liquid CO2 injection in
  // depleted reservoirs (vapor CO2, liquid CO2, aqueous, and hydrate or ice)
  recursive_exposer_nc_np_t<engine_super_exposer, py::module, 2, 3, 4, true> re6;
  re6.expose(m);
}

#endif //PYBIND11_ENABLED
