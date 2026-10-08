#ifdef PYBIND11_ENABLED
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "multi_index_key.hpp"

namespace py = pybind11;

// Split into 4 parts by N_DIMS range (2 dims × MAX_DIMS ops each)
// to enable parallel compilation and reduce per-TU memory usage.
void pybind_operator_set_interpolator_all_part1(py::module& m);  // N_DIMS 1-2
void pybind_operator_set_interpolator_all_part2(py::module& m);  // N_DIMS 3-4
void pybind_operator_set_interpolator_all_part3(py::module& m);  // N_DIMS 5-6
void pybind_operator_set_interpolator_all_part4(py::module& m);  // N_DIMS 7-8

void pybind_operator_set_interpolator_all(py::module& m)
{
	pybind_operator_set_interpolator_all_part1(m);
	pybind_operator_set_interpolator_all_part2(m);
	pybind_operator_set_interpolator_all_part3(m);
	pybind_operator_set_interpolator_all_part4(m);

	// Defined in this file because it is compiled like the interpolator instantiations
	// (by nvcc in CUDA builds), so these place a node exactly where they do.
	m.def("point_coordinates",
		[](py::array_t<double, py::array::c_style | py::array::forcecast> axes_origin,
		   py::array_t<double, py::array::c_style | py::array::forcecast> axes_step,
		   py::array_t<int32_t, py::array::c_style | py::array::forcecast> key) {
			const py::ssize_t n = key.size();
			if (axes_origin.size() != n || axes_step.size() != n)
				throw std::invalid_argument("point_coordinates: axes_origin, axes_step and key must have equal length");
			const double *o = axes_origin.data();
			const double *s = axes_step.data();
			const int32_t *k = key.data();
			// A std::vector shape selects the ShapeContainer constructor (see single_try_get_point)
			py::array_t<double> coordinates(std::vector<py::ssize_t>{n});
			double *c = coordinates.mutable_data();
			for (py::ssize_t i = 0; i < n; ++i)
				c[i] = get_axis_point_coordinate(o[i], s[i], k[i]);
			return coordinates;
		},
		"Coordinates of the OBL grid node with the int32 multi-index key on the axes (axes_origin, axes_step), "
		"bitwise those at which the adaptive interpolators evaluate that node",
		py::arg("axes_origin"), py::arg("axes_step"), py::arg("key"));

	m.def("point_key",
		[](py::array_t<double, py::array::c_style | py::array::forcecast> axes_origin,
		   py::array_t<double, py::array::c_style | py::array::forcecast> axes_step,
		   py::array_t<double, py::array::c_style | py::array::forcecast> state) -> py::object {
			const py::ssize_t n = axes_origin.size();
			if (axes_step.size() != n || state.size() < n)
				throw std::invalid_argument("point_key: axes_origin and axes_step must have equal length, state at least that length");
			const double *o = axes_origin.data();
			const double *s = axes_step.data();
			const double *x = state.data();
			py::array_t<int32_t> key(std::vector<py::ssize_t>{n});
			int32_t *k = key.mutable_data();
			for (py::ssize_t i = 0; i < n; ++i)
			{
				const double idx = std::nearbyint((x[i] - o[i]) / s[i]);
				if (!(std::fabs(idx) <= 2147483647.0)) // out of int32 range, or NaN
					return py::none();
				k[i] = static_cast<int32_t>(idx);
				if (get_axis_point_coordinate(o[i], s[i], k[i]) != x[i])
					return py::none();
			}
			return key;
		},
		"int32 multi-index key of the OBL grid node that state[:len(axes_origin)] is exactly (at the coordinates "
		"point_coordinates gives), or None if the state is not exactly a grid node",
		py::arg("axes_origin"), py::arg("axes_step"), py::arg("state"));
}

#endif //PYBIND11_ENABLED
