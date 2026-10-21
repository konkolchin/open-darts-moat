#include "py_globals_interpolation.h"
#include "py_evaluator_iface.h"
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

void pybind_interpolation_common(py::module &);
void pybind_operator_set_interpolator_all(py::module &);
void pybind_operator_set_interpolator_super(py::module &);
void pybind_operator_set_interpolator_rates(py::module &);
void pybind_operator_set_interpolator_pz_cap_gra(py::module &);
void pybind_operator_set_interpolator_pze_gra(py::module &);

PYBIND11_MODULE(interpolators, m)
{
  m.doc() = "open-DARTS interpolation library";

  pybind_interpolation_common(m);
  pybind_operator_set_interpolator_all(m);
  pybind_operator_set_interpolator_super(m);
  pybind_operator_set_interpolator_rates(m);
  pybind_operator_set_interpolator_pz_cap_gra(m);
  pybind_operator_set_interpolator_pze_gra(m);
}
