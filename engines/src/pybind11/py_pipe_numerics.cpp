#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <stdexcept>
#include "pipe_correlations.h"

namespace py = pybind11;
using numerical_array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
constexpr py::ssize_t item_stride = sizeof(double);

numerical_array vector_output(py::ssize_t n)
{
    return numerical_array({n}, {item_stride});
}

numerical_array matrix_output(py::ssize_t n, py::ssize_t m)
{
    return numerical_array({n, m}, {m * item_stride, item_stride});
}

void shape(const numerical_array& a, py::ssize_t n)
{
    if (a.ndim() != 1 || a.shape(0) != n)
        throw std::invalid_argument("Inconsistent pipe numerical vector shape");
}

template <size_t N>
py::ssize_t derivative_shape(const std::array<numerical_array, N>& derivatives, py::ssize_t n)
{
    if (derivatives[0].ndim() != 2) throw std::invalid_argument("Pipe derivatives must be matrices");
    const auto nd = derivatives[0].shape(1);
    for (const auto& a : derivatives)
        if (a.ndim() != 2 || a.shape(0) != n || a.shape(1) != nd)
            throw std::invalid_argument("Inconsistent pipe derivative matrix shape");
    return nd;
}

py::tuple mixtures(const std::array<numerical_array, 4>& properties, const numerical_array& profile,
                   const std::array<numerical_array, 4>& derivatives)
{
    const auto n = profile.size();
    shape(profile, n);
    for (const auto& a : properties) shape(a, n);
    const auto nd = derivative_shape(derivatives, n);
    auto rho = vector_output(n), adjusted = vector_output(n);
    auto drho = matrix_output(n, nd), dadjusted = matrix_output(n, nd);
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const double sg = properties[0].data()[i], sl = properties[1].data()[i];
            const double rg = properties[2].data()[i], rl = properties[3].data()[i], c0 = profile.data()[i];
            const auto value = darts_pipe::mixture(sg, sl, rg, rl, c0);
            rho.mutable_data()[i] = value.density;
            adjusted.mutable_data()[i] = value.adjusted_density;
            for (py::ssize_t j = 0; j < nd; ++j) {
                const auto k = i * nd + j;
                const auto d = darts_pipe::mixture_derivative(sg, sl, rg, rl, c0,
                    derivatives[0].data()[k], derivatives[1].data()[k],
                    derivatives[2].data()[k], derivatives[3].data()[k]);
                drho.mutable_data()[k] = d.density;
                dadjusted.mutable_data()[k] = d.adjusted_density;
            }
        }
    }
    return py::make_tuple(rho, adjusted, drho, dadjusted);
}

py::tuple momentum(const std::array<numerical_array, 10>& fields,
                   const std::array<numerical_array, 3>& derivatives, double area, double timestep)
{
    const auto n = fields[0].size();
    for (const auto& a : fields) shape(a, n);
    const auto nd = derivative_shape(derivatives, n);
    if (!std::isfinite(area) || area <= 0 || !std::isfinite(timestep) || timestep <= 0)
        throw std::invalid_argument("Pipe area and timestep must be positive and finite");
    auto flux = vector_output(n), velocity = vector_output(n), dflux = matrix_output(n, nd);
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const double dx = fields[2].data()[i], g = fields[3].data()[i], rho = fields[4].data()[i];
            const double w = fields[5].data()[i];
            if (!std::isfinite(dx) || dx <= 0) throw std::invalid_argument("Pipe connection length must be positive and finite");
            const double value = darts_pipe::mixture_mass_flux(fields[1].data()[i] - fields[0].data()[i],
                dx, g, rho, w, fields[6].data()[i], fields[7].data()[i], fields[8].data()[i],
                fields[9].data()[i], area, timestep);
            flux.mutable_data()[i] = value;
            velocity.mutable_data()[i] = value / rho;
            for (py::ssize_t j = 0; j < nd; ++j) {
                const auto k = i * nd + j;
                dflux.mutable_data()[k] = darts_pipe::mixture_mass_flux_derivative(
                    derivatives[0].data()[k], derivatives[1].data()[k], derivatives[2].data()[k], dx, g, w);
            }
        }
    }
    return py::make_tuple(flux, velocity, dflux);
}

py::tuple friction(const std::array<numerical_array, 6>& fields, double diameter, double roughness, bool wang)
{
    const auto n = fields[0].size();
    for (const auto& a : fields) shape(a, n);
    if (!std::isfinite(diameter) || diameter <= 0 || !std::isfinite(roughness)
        || roughness < 0 || roughness >= 3.7065)
        throw std::invalid_argument("Invalid pipe diameter or relative roughness for friction");
    auto viscosity = vector_output(n), factor = vector_output(n);
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const double sg = fields[0].data()[i], sl = fields[1].data()[i];
            const double mu = (sg * fields[2].data()[i] + sl * fields[3].data()[i]) / (sg + sl);
            const double re = fields[4].data()[i] * ::fabs(fields[5].data()[i]) * diameter / mu;
            viscosity.mutable_data()[i] = mu;
            factor.mutable_data()[i] = darts_pipe::fanning_friction(re, roughness, wang);
        }
    }
    return py::make_tuple(viscosity, factor);
}

py::tuple evaluate_drift_flux_coefficients(const numerical_array& fields, const darts_pipe::drift_flux_parameters& parameters,
                             bool profile_enabled, bool drift_enabled)
{
    if (fields.ndim() != 2 || fields.shape(1) != 11)
        throw std::invalid_argument("Accepted pipe face fields must have shape (n, 11)");
    const auto n = fields.shape(0);
    auto profile = vector_output(n), drift = vector_output(n), ku = vector_output(n), vc = vector_output(n);
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            const double* v = fields.data() + i * 11;
            const darts_pipe::accepted_face face{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]};
            if (face.sg > 0 && face.sl > 0) {
                for (int k = 0; k < 11; ++k)
                    if (!std::isfinite(v[k])) throw std::invalid_argument("Pipe drift inputs must be finite");
                if (face.rg <= 0 || face.rl <= 0 || face.mul <= 0)
                    throw std::invalid_argument("Pipe drift requires positive phase densities and liquid viscosity");
                if (parameters.model != darts_pipe::drift_flux_model::bravo
                    && (face.rl <= face.rg || face.sigma <= 0))
                    throw std::invalid_argument("Gas-liquid drift requires positive density contrast and surface tension");
            }
            const auto value = darts_pipe::drift_flux_closure(face, parameters, profile_enabled, drift_enabled);
            profile.mutable_data()[i] = value.profile;
            drift.mutable_data()[i] = value.drift;
            ku.mutable_data()[i] = value.kutateladze;
            vc.mutable_data()[i] = value.capillary_velocity;
        }
    }
    return py::make_tuple(profile, drift, ku, vc);
}

double source_momentum(double molar_rate, const numerical_array& composition, const numerical_array& mw,
                       double area, const std::array<double, 4>& phase)
{
    shape(composition, mw.size());
    shape(mw, mw.size());
    if (!std::isfinite(area) || area <= 0) throw std::invalid_argument("Boundary pipe area must be positive");
    double mass_rate = 0;
    for (py::ssize_t c = 0; c < mw.size(); ++c) mass_rate += molar_rate * composition.data()[c] * mw.data()[c];
    mass_rate /= 86400;
    if (mass_rate == 0) return 0;
    const double sg = phase[0], sl = phase[1], rg = phase[2], rl = phase[3];
    const bool has_liquid = rl > 0 && sl > 1e-12;
    double vg = 0, vl = 0;
    if (sg == 0 && has_liquid) vl = mass_rate / rl / area;
    else if (sg == 1 || !has_liquid) vg = mass_rate / rg / area;
    else if (sg > 0 && has_liquid) {
        const double gas_fraction = sg * rg / (sg * rg + sl * rl);
        vg = mass_rate * gas_fraction / rg / (area * sg);
        vl = mass_rate * (1 - gas_fraction) / rl / (area * sl);
    } else throw std::invalid_argument("Invalid source phase holdup");
    return area * (rg * sg * vg * vg + rl * sl * vl * vl);
}

py::tuple lagged_transport(const std::array<numerical_array, 6>& phase, const numerical_array& distances,
                          const numerical_array& previous_velocity, const numerical_array& friction,
                          double area, double perimeter, double dt, double first_momentum, double last_momentum)
{
    const auto n = phase[0].size();
    for (const auto& a : phase) shape(a, n);
    shape(distances, n + 2); shape(previous_velocity, n); shape(friction, n);
    if (area <= 0 || perimeter <= 0 || dt <= 0) throw std::invalid_argument("Transport geometry and timestep must be positive");
    auto left = vector_output(n), right = vector_output(n), weight = vector_output(n);
    std::vector<double> interface_momentum(n + 2), segment_momentum(n + 1);
    interface_momentum.front() = first_momentum;
    interface_momentum.back() = last_momentum;
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i)
            interface_momentum[i + 1] = area * (
                phase[2].data()[i] * phase[0].data()[i] * ::pow(phase[4].data()[i], 2)
                + phase[3].data()[i] * phase[1].data()[i] * ::pow(phase[5].data()[i], 2));
        for (py::ssize_t i = 0; i < n + 1; ++i) {
            const double dm = distances.data()[i], dp = distances.data()[i + 1];
            if (dm <= 0 || dp <= 0) throw std::invalid_argument("Transport distances must be positive");
            segment_momentum[i] = (area * interface_momentum[i] / dm + area * interface_momentum[i + 1] / dp)
                / (area / dm + area / dp);
        }
        for (py::ssize_t i = 0; i < n; ++i) {
            left.mutable_data()[i] = segment_momentum[i];
            right.mutable_data()[i] = segment_momentum[i + 1];
            weight.mutable_data()[i] = 1 / (1 / dt + perimeter * friction.data()[i]
                * ::fabs(previous_velocity.data()[i]) / (2 * area));
        }
    }
    return py::make_tuple(left, right, weight);
}
} // namespace

void pybind_pipe_numerics(py::module_& m)
{
    using namespace darts_pipe;
    py::enum_<drift_flux_model>(m, "pipe_drift_flux_model")
        .value("SHI", drift_flux_model::shi).value("TANG_OLGAS", drift_flux_model::tang_olgas)
        .value("TANG_TUFFP", drift_flux_model::tang_tuffp).value("BAI", drift_flux_model::bai)
        .value("BHAGWAT_GHAJAR", drift_flux_model::bhagwat_ghajar).value("BRAVO", drift_flux_model::bravo);
    py::class_<drift_flux_parameters>(m, "pipe_drift_flux_parameters")
        .def(py::init<>()).def_readwrite("model", &drift_flux_parameters::model)
        .def_readwrite("diameter", &drift_flux_parameters::diameter)
        .def_readwrite("relative_roughness", &drift_flux_parameters::relative_roughness)
        .def_readwrite("gravity", &drift_flux_parameters::gravity)
        .def_readwrite("profile_max", &drift_flux_parameters::profile_max)
        .def_readwrite("flooding_multiplier", &drift_flux_parameters::flooding_multiplier);
    m.def("pipe_mixture_properties", &mixtures);
    m.def("pipe_momentum_update", &momentum);
    m.def("pipe_friction", &friction);
    m.def("pipe_drift_flux_coefficients", &evaluate_drift_flux_coefficients);
    m.def("pipe_source_momentum", &source_momentum);
    m.def("pipe_lagged_transport", &lagged_transport);
    m.def("pipe_ramp_rate", [](double time, double duration, double target) {
        if (duration < 0 || !std::isfinite(time) || !std::isfinite(duration) || !std::isfinite(target))
            throw std::invalid_argument("Invalid prescribed rate ramp");
        return time < duration ? time / duration * target : target;
    });
}
