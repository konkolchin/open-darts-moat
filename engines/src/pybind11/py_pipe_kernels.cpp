// Compiled pipe kernels; numerical arrays use SI units.
//
// The interfaces are in engines/src/pipe_kernels.h, with implementations
// in pipe_kernels.cpp.
// This file exposes the Python bindings. Rebuild darts.engines after numerical
// kernel or binding changes.
//
// pipe_average_phase_properties
// Average one phase's segment properties at the internal pipe interfaces.
//
// For N segments, return N - 1 interface values. When both neighboring
// segments contain the phase, density and viscosity use arithmetic means;
// composition is weighted by density times saturation. When only one side
// contains the phase, copy that side's properties.
//
// Liquid presence is determined by positive density times saturation; if
// neither side has liquid, return zeros. Gas presence is determined by
// nonzero saturation; if neither side has gas, copy the right side.
//
// :param saturation: Segment phase saturations, shape (N,).
// :param density: Segment phase densities [kg/m3], shape (N,).
// :param viscosity: Segment phase viscosities [Pa.s], shape (N,).
// :param composition: Segment component mass fractions, shape (N, nc_fl).
// :param liquid: Whether to use the liquid presence and zero-weight rules.
// :return: Interface density, viscosity, and component mass-fraction arrays,
//     with shapes (N - 1,), (N - 1,), and (N - 1, nc_fl), respectively.
//
// pipe_colebrook_fanning
// Solve the Fanning Colebrook equation in inverse square-root coordinates.
//
// With u = 1 / sqrt(f_F), solve
// u + 4 * log10(relative_roughness / 3.7065 + 1.2613 * u / Re) = 0.
// Here f_F is the Fanning factor, equal to one quarter of the Darcy factor.
//
// Newton iterations start from f_F = 0.005. A nonpositive proposed u is
// replaced by half the current u to keep the logarithm argument positive.
// Stop when the relative change in u is at most 1e-13, or after 30 iterations.
// Return the final estimate without a convergence flag. The native friction
// dispatcher uses this solver for turbulent flow and has no fsolve fallback.
//
// :param reynolds: One-dimensional turbulent Reynolds numbers, Re >= 2400.
// :param relative_roughness: Wall roughness divided by internal pipe diameter;
//     must satisfy 0 <= relative_roughness < 3.7065 for this solver.
// :return: Dimensionless Fanning friction factors, one per Reynolds number.
//
// pipe_phase_velocities
// Evaluate gas and combined-liquid velocities and optional local OBL derivatives.
//
// Positive velocity at interface i points from segment i to segment i + 1.
// A phase cannot flow from a segment where its saturation is zero: both its
// velocity and derivative row are set to zero for such an upstream segment.
// The profile parameter C00 and drift velocity vD0 are held fixed when
// differentiating; their derivatives are not included.
//
// :param segment_saturations: Tuple (sG, sL) of segment saturation arrays,
//     each with N entries; sL combines the mobile liquid phases.
// :param face_properties: Tuple (sG_face, sL_face, rhoG_face, rhoL_face), each
//     with N - 1 entries; densities are in kg/m3.
// :param coefficients: Tuple (C00, rhoM_vM, rhoM_adjusted_face, vD0) of
//     interface arrays: dimensionless profile parameter, mixture mass flux
//     [kg/m2/s], adjusted mixture density [kg/m3], and drift velocity [m/s].
// :param derivatives: Tuple of derivatives for sG_face, sL_face, rhoG_face,
//     rhoL_face, rhoM_vM, and rhoM_adjusted_face, in that order. Each array
//     has shape (N - 1, 2 * n_vars), with left-segment variables followed by
//     right-segment variables. When differentiation is disabled, pass arrays
//     with shape (N - 1, 0).
// :param differentiate: Whether to compute the local OBL velocity derivatives.
// :return: Tuple (vG, vL, vG_der, vL_der). Velocities are interface arrays in
//     m/s; derivatives are per primary variable and have shape
//     (N - 1, 2 * n_vars), or (N - 1, 0) when differentiation is disabled.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <array>
#include <stdexcept>
#include <string>
#include "pipe_kernels.h"
#include "pipe_equipment.h"

namespace py = pybind11;
using pipe_array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
void vector_shape(const pipe_array& a, py::ssize_t n)
{
    if (a.ndim() != 1 || a.shape(0) != n)
        throw std::invalid_argument("Pipe kernel input has an inconsistent vector shape");
}

py::tuple phase_velocities(const std::array<pipe_array, 2>& segments,
                          const std::array<pipe_array, 4>& properties,
                          const std::array<pipe_array, 4>& coefficients,
                          const std::array<pipe_array, 6>& derivatives, bool differentiate)
{
    const auto n = properties[0].size();
    for (const auto& a : segments) vector_shape(a, n + 1);
    for (const auto& a : properties) vector_shape(a, n);
    for (const auto& a : coefficients) vector_shape(a, n);
    if (derivatives[0].ndim() != 2)
        throw std::invalid_argument("Pipe derivative inputs must be matrices");
    const py::ssize_t nd = differentiate ? derivatives[0].shape(1) : 0;
    for (const auto& a : derivatives)
        if (a.ndim() != 2 || a.shape(0) != n || a.shape(1) != nd)
            throw std::invalid_argument("Pipe derivative input has an inconsistent matrix shape");
    const py::ssize_t stride = sizeof(double);
    pipe_array vg({n}, {stride}), vl({n}, {stride});
    pipe_array dg({n, nd}, {nd * stride, stride}), dl({n, nd}, {nd * stride, stride});
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const darts_pipe::phase_face f{properties[0].data()[i], properties[1].data()[i],
                properties[2].data()[i], properties[3].data()[i], coefficients[0].data()[i],
                coefficients[1].data()[i], coefficients[2].data()[i], coefficients[3].data()[i]};
            auto v = darts_pipe::velocity(f);
            // Positive velocity points i -> i+1. A phase absent from its
            // upstream segment has zero velocity and zero derivative row.
            const bool stop_g = (v.gas > 0 && segments[0].data()[i] == 0)
                             || (v.gas < 0 && segments[0].data()[i + 1] == 0);
            const bool stop_l = (v.liquid > 0 && segments[1].data()[i] == 0)
                             || (v.liquid < 0 && segments[1].data()[i + 1] == 0);
            vg.mutable_data()[i] = stop_g ? 0.0 : v.gas;
            vl.mutable_data()[i] = stop_l ? 0.0 : v.liquid;
            for (py::ssize_t j = 0; j < nd; ++j) {
                const auto k = i * nd + j;
                const darts_pipe::phase_face_derivative d{derivatives[0].data()[k], derivatives[1].data()[k],
                    derivatives[2].data()[k], derivatives[3].data()[k], derivatives[4].data()[k], derivatives[5].data()[k]};
                const auto dv = darts_pipe::velocity_derivative(f, d);
                dg.mutable_data()[k] = stop_g ? 0.0 : dv.gas;
                dl.mutable_data()[k] = stop_l ? 0.0 : dv.liquid;
            }
        }
    }
    return py::make_tuple(vg, vl, dg, dl);
}

// N segment values produce N-1 faces, with an (N,nc) mass-composition
// input and (N-1,nc) output. Density/viscosity arithmetic means and
// density*holdup composition weights match the native accepted-state averages.
py::tuple average_properties(const pipe_array& saturation, const pipe_array& density,
                            const pipe_array& viscosity, const pipe_array& composition, bool liquid)
{
    if (saturation.ndim() != 1 || saturation.size() < 1)
        throw std::invalid_argument("Pipe saturation must be a nonempty vector");
    const auto ns = saturation.size();
    vector_shape(density, ns);
    vector_shape(viscosity, ns);
    if (composition.ndim() != 2 || composition.shape(0) != ns)
        throw std::invalid_argument("Pipe composition must have one row per segment");
    const auto n = ns - 1, nc = composition.shape(1);
    const py::ssize_t stride = sizeof(double);
    pipe_array rho({n}, {stride}), mu({n}, {stride}), x({n, nc}, {nc * stride, stride});
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const double lw = density.data()[i] * saturation.data()[i];
            const double rw = density.data()[i + 1] * saturation.data()[i + 1];
            const bool right = liquid ? lw == 0 && rw > 0 : saturation.data()[i] == 0;
            const bool left = liquid ? rw == 0 && lw > 0 : saturation.data()[i + 1] == 0;
            const bool average = !liquid || lw + rw > 0;
            if (right || left) {
                const auto side = right ? i + 1 : i;
                rho.mutable_data()[i] = density.data()[side];
                mu.mutable_data()[i] = viscosity.data()[side];
                for (py::ssize_t c = 0; c < nc; ++c)
                    x.mutable_data()[i * nc + c] = composition.data()[side * nc + c];
            } else {
                rho.mutable_data()[i] = average ? (density.data()[i] + density.data()[i + 1]) / 2 : 0;
                mu.mutable_data()[i] = average ? (viscosity.data()[i] + viscosity.data()[i + 1]) / 2 : 0;
                for (py::ssize_t c = 0; c < nc; ++c)
                    x.mutable_data()[i * nc + c] = average ?
                        (composition.data()[i * nc + c] * lw + composition.data()[(i + 1) * nc + c] * rw) / (lw + rw) : 0;
            }
        }
    }
    return py::make_tuple(rho, mu, x);
}
} // namespace

void pybind_pipe_kernels(py::module_& m)
{
    using namespace darts_pipe;
    py::class_<tabulated_curve>(m, "pipe_equipment_curve")
        .def(py::init([](py::iterable x, py::iterable y) {
            std::vector<double> abscissa, ordinate;
            for (auto value : x) abscissa.push_back(py::cast<double>(value));
            for (auto value : y) ordinate.push_back(py::cast<double>(value));
            return tabulated_curve(std::move(abscissa), std::move(ordinate));
        }))
        .def("evaluate", &tabulated_curve::evaluate);
    py::class_<liquid_pump_result>(m, "pipe_liquid_pump_result")
        .def_readonly("pressure_rise", &liquid_pump_result::pressure_rise)
        .def_readonly("fluid_power", &liquid_pump_result::fluid_power)
        .def_readonly("enthalpy_rise", &liquid_pump_result::enthalpy_rise)
        .def_readonly("pressure_derivatives", &liquid_pump_result::pressure_derivatives)
        .def_readonly("power_derivatives", &liquid_pump_result::power_derivatives)
        .def_readonly("enthalpy_derivatives", &liquid_pump_result::enthalpy_derivatives);
    py::class_<incompressible_liquid_pump>(m, "pipe_incompressible_liquid_pump")
        .def(py::init([](tabulated_curve head, tabulated_curve efficiency, double reference_speed,
                        double gravity, double rated_flow, const std::string& interpolation) {
            if (interpolation != "suter" && interpolation != "linear")
                throw std::invalid_argument("Pump interpolation must be 'suter' or 'linear'");
            return incompressible_liquid_pump(std::move(head), std::move(efficiency), reference_speed,
                gravity, rated_flow, interpolation == "suter" ? pump_curve_interpolation::SUTER : pump_curve_interpolation::LINEAR);
        }), py::arg("head"), py::arg("efficiency"), py::arg("reference_speed"), py::arg("gravity"),
            py::arg("rated_flow") = 0.0, py::arg("interpolation") = "suter")
        .def("evaluate", &incompressible_liquid_pump::evaluate);
    m.def("pipe_polytropic_compressor_work", &polytropic_compressor_work);
    py::class_<compressor_connection_result>(m, "pipe_compressor_connection_result")
        .def_readonly("mass_flux", &compressor_connection_result::mass_flux)
        .def_readonly("mass_rate", &compressor_connection_result::mass_rate)
        .def_readonly("volume_rate", &compressor_connection_result::volume_rate)
        .def_readonly("pressure_rise", &compressor_connection_result::pressure_rise)
        .def_readonly("discharge_pressure", &compressor_connection_result::discharge_pressure)
        .def_readonly("pressure_ratio", &compressor_connection_result::pressure_ratio)
        .def_readonly("temperature_ratio", &compressor_connection_result::temperature_ratio)
        .def_readonly("specific_work", &compressor_connection_result::specific_work)
        .def_readonly("fluid_power", &compressor_connection_result::fluid_power)
        .def_readonly("surge_volume_rate", &compressor_connection_result::surge_volume_rate);
    py::class_<gas_compressor>(m, "pipe_gas_compressor")
        .def(py::init([](py::iterable mass_rates, py::iterable speeds, py::iterable pressure_ratios,
                        py::iterable temperature_ratios, py::iterable surge_mass_rates,
                        double reference_temperature, double reference_pressure) {
            auto values = [](py::iterable input) {
                std::vector<double> result;
                for (auto value : input) result.push_back(py::cast<double>(value));
                return result;
            };
            auto table = [&](py::iterable rows) {
                std::vector<std::vector<double>> result;
                for (auto row : rows) result.push_back(values(py::reinterpret_borrow<py::iterable>(row)));
                return result;
            };
            return gas_compressor(values(mass_rates), values(speeds), table(pressure_ratios),
                table(temperature_ratios), values(surge_mass_rates), reference_temperature, reference_pressure);
        }),
             py::arg("corrected_mass_rates"), py::arg("corrected_speeds"), py::arg("pressure_ratios"),
             py::arg("temperature_ratios"), py::arg("surge_mass_rates"),
             py::arg("reference_temperature") = 288.0, py::arg("reference_pressure") = 101300.0)
        .def("characteristic", &gas_compressor::characteristic)
        .def("solve", &gas_compressor::solve, py::arg("base_flux"), py::arg("face_density"), py::arg("inlet_pressure"),
             py::arg("inlet_temperature"), py::arg("inlet_density"), py::arg("area"),
             py::arg("pressure_weight"), py::arg("speed"), py::arg("security_factor") = 1.0);
    py::class_<pump_connection_result>(m, "pipe_pump_connection_result")
        .def_readonly("mass_flux", &pump_connection_result::mass_flux)
        .def_readonly("volume_rate", &pump_connection_result::volume_rate)
        .def_readonly("pressure_rise", &pump_connection_result::pressure_rise)
        .def_readonly("fluid_power", &pump_connection_result::fluid_power)
        .def_readonly("flux_derivatives", &pump_connection_result::flux_derivatives)
        .def_readonly("power_derivatives", &pump_connection_result::power_derivatives);
    m.def("pipe_solve_pump_connection", &solve_pump_connection);
    m.def("pipe_phase_velocities", &phase_velocities);
    m.def("pipe_average_phase_properties", &average_properties);
    m.def("pipe_colebrook_fanning", [](const pipe_array& reynolds, double roughness) {
        if (reynolds.ndim() != 1)
            throw std::invalid_argument("Pipe Reynolds numbers must be a vector");
        pipe_array result({reynolds.size()}, {py::ssize_t(sizeof(double))});
        {
            py::gil_scoped_release release;
            for (py::ssize_t i = 0; i < reynolds.size(); ++i)
                result.mutable_data()[i] = darts_pipe::colebrook_fanning(reynolds.data()[i], roughness);
        }
        return result;
    });
}
