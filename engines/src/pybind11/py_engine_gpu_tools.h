#ifndef PY_ENGINE_GPU_TOOLS_H
#define PY_ENGINE_GPU_TOOLS_H

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <type_traits>

#include "engine_base_gpu.h"

namespace py = pybind11;

// (rows, cols, diag, values) of the assembled GPU Jacobian, copied for tests and diagnostics
inline py::tuple gpu_jacobian_snapshot(engine_base_gpu &engine)
{
  std::vector<index_t> rows, cols, diag;
  std::vector<value_t> values;
  engine.jacobian_snapshot(rows, cols, diag, values);
  // shape and strides as vectors: the count constructors of pybind11 give these arrays a zero stride under nvcc
  auto copy = [](const auto &v)
  {
    using T = typename std::decay_t<decltype(v)>::value_type;
    const std::vector<py::ssize_t> shape(1, static_cast<py::ssize_t>(v.size())), strides(1, sizeof(T));
    py::array_t<T> out(shape, strides);
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
  };
  return py::make_tuple(copy(rows), copy(cols), copy(diag), copy(values));
}

// Device buffers that Python code updates from host arrays with copy_data_to_device (the Newton loop uploads RHS after a
// set_rhs_flux override); the GPU engine bindings share them.
template <class Class>
Class def_gpu_state_accessors(Class cls)
{
  using E = typename Class::type;
  cls.def("get_X_d", [](const E &self) -> py::capsule { return py::capsule(self.X_d, "double_ptr"); })
      // previous-timestep state: push host edits of engine.Xn with copy_data_to_device(engine.Xn, engine.get_Xn_d())
      .def("get_Xn_d", [](const E &self) -> py::object {
        if (!self.Xn_d) return py::none();
        return py::capsule(&(self.Xn_d), "double_ptr_ptr");
      })
      .def("get_RHS_d", [](const E &self) -> py::capsule { return py::capsule(self.RHS_d, "double_ptr"); })
      // Device copy of mesh.tran, made by init() and read at every assembly: after editing mesh.tran on the host
      // (e.g. shutting perforations), push it with copy_data_to_device(mesh.tran, engine.get_mesh_tran_d()).
      // None before init(), which copies the host array itself.
      .def("get_mesh_tran_d", [](const E &self) -> py::object {
        if (!self.mesh_tran_d) return py::none();
        return py::capsule(&(self.mesh_tran_d), "double_ptr_ptr");
      });
  return cls;
}

#endif // PY_ENGINE_GPU_TOOLS_H
