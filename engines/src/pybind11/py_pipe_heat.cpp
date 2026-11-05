#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <stdexcept>
#include "engine_base.h"
#include "ms_well.h"
#include "pipe_heat_transfer.h"

namespace py = pybind11;
using heat_array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
class formation_heat {
    std::vector<double> earth_temperature_, conductivity_, diffusivity_, length_;
    std::vector<bool> excluded_;
    double inside_radius_, outer_radius_, overall_u_;
    darts_pipe::semi_analytical_lateral_heat_exchange_time_function time_function_;

    double conductance(size_t i, double time_days) const
    {
        const double resistance = darts_pipe::formation_resistance(time_days * 86400,
            diffusivity_[i], outer_radius_, time_function_);
        if (!std::isfinite(resistance) || resistance < 0)
            throw std::domain_error("Formation time function is outside its positive-resistance domain");
        const double value = darts_pipe::formation_conductance(conductivity_[i], length_[i],
            resistance, inside_radius_, overall_u_);
        if (!std::isfinite(value)) throw std::domain_error("Formation conductance is singular at the requested time");
        return value;
    }

public:
    formation_heat(const std::array<heat_array, 4>& fields, double inside_radius,
                   double outer_radius, double overall_u, darts_pipe::semi_analytical_lateral_heat_exchange_time_function time_function,
                   const py::iterable& excluded)
        : inside_radius_(inside_radius), outer_radius_(outer_radius), overall_u_(overall_u), time_function_(time_function)
    {
        if (!std::isfinite(inside_radius) || inside_radius <= 0 || !std::isfinite(outer_radius)
            || outer_radius <= 0 || overall_u <= 0 || std::isnan(overall_u))
            throw std::invalid_argument("Heat-transfer radii and overall U must be positive");
        const auto n = fields[0].size();
        for (const auto& a : fields)
            if (a.ndim() != 1 || a.size() != n)
                throw std::invalid_argument("Formation fields must have matching vector shapes");
        for (py::ssize_t i = 0; i < n; ++i) {
            for (const auto& a : fields)
                if (!std::isfinite(a.data()[i])) throw std::invalid_argument("Formation fields must be finite");
            if (fields[1].data()[i] <= 0 || fields[2].data()[i] <= 0 || fields[3].data()[i] <= 0)
                throw std::invalid_argument("Formation conductivity, diffusivity and length must be positive");
        }
        earth_temperature_.assign(fields[0].data(), fields[0].data() + n);
        conductivity_.assign(fields[1].data(), fields[1].data() + n);
        diffusivity_.assign(fields[2].data(), fields[2].data() + n);
        length_.assign(fields[3].data(), fields[3].data() + n);
        excluded_.assign(n, false);
        for (auto item : excluded) {
            const auto i = py::cast<py::ssize_t>(item);
            if (i < 0 || i >= n) throw std::out_of_range("Invalid excluded formation segment");
            excluded_[i] = true;
        }
    }

    py::tuple evaluate(const heat_array& temperature, double time_days) const
    {
        const py::ssize_t n = earth_temperature_.size(), stride = sizeof(double);
        if (temperature.ndim() != 1 || temperature.size() != n || !std::isfinite(time_days) || time_days < 0)
            throw std::invalid_argument("Formation evaluation requires matching temperatures and nonnegative time");
        heat_array watts({n}, {stride}), daily({n}, {stride}), conductances({n}, {stride});
        {
            py::gil_scoped_release release;
            for (py::ssize_t i = 0; i < n; ++i) {
                const double c = excluded_[i] ? 0 : conductance(i, time_days);
                watts.mutable_data()[i] = c * (earth_temperature_[i] - temperature.data()[i]);
                // W -> kJ/day: 24*60*60/1000 = 86.4. Excluded cells have
                // zero conductance and therefore zero heat and derivative.
                daily.mutable_data()[i] = watts.data()[i] * 86.4;
                conductances.mutable_data()[i] = c * 86.4;
            }
        }
        return py::make_tuple(watts, daily, conductances);
    }

    void apply(engine_base& engine, ms_well& well, const py::iterable& selected,
               int temperature_op, double dt, double time_days) const
    {
        const size_t n = earth_temperature_.size();
        const size_t nv = engine.n_vars, no = engine.n_ops;
        if (!engine.Jacobian || !nv || temperature_op < 0 || size_t(temperature_op) >= no
            || !std::isfinite(dt) || dt <= 0 || !std::isfinite(time_days) || time_days <= 0
            || size_t(well.num_segments) != n || engine.RHS.size() % nv != 0)
            throw std::invalid_argument("Invalid engine or formation assembly configuration");
        const size_t nb = engine.RHS.size() / nv;
        if (engine.op_vals_arr.size() < nb * no || engine.op_ders_arr.size() < nb * no * nv)
            throw std::invalid_argument("Current engine operators are unavailable for formation assembly");
        std::vector<size_t> indices;
        std::vector<bool> seen(n, false);
        for (auto item : selected) {
            const int i = py::cast<int>(item);
            if (i < 0 || size_t(i) >= n || seen[i]) throw std::invalid_argument("Invalid or duplicate formation segment");
            seen[i] = true;
            // A controlled wellhead energy row is a control equation, so
            // it must not receive lateral heat. Explicit exclusions also
            // cover perforated segments selected to omit this heat path.
            if (excluded_[i] || (i == 0 && well.control.get_well_control_type() != well_control_iface::NONE)) continue;
            const auto block = well.well_head_idx + i;
            if (block < 0 || size_t(block) >= nb) throw std::out_of_range("Formation segment is outside the mesh");
            indices.push_back(i);
        }
        // Validate all conductances before changing any residual or matrix entry.
        std::vector<double> conductances;
        for (auto i : indices) conductances.push_back(conductance(i, time_days) * 86.4);
        auto* values = engine.Jacobian->get_values();
        const auto* diagonal = engine.Jacobian->get_diag_ind();
        {
            py::gil_scoped_release release;
            for (size_t k = 0; k < indices.size(); ++k) {
                const auto i = indices[k], block = size_t(well.well_head_idx) + i;
                const auto op = block * no + temperature_op;
                // q=C*(T_earth-T) [kJ/day]. The energy residual is -q*dt;
                // its derivative is C*dt*dT/dx using the current engine
                // temperature operator for both PT and PH formulations.
                const double coefficient = conductances[k] * dt;
                engine.RHS[block * nv + nv - 1] -= coefficient * (earth_temperature_[i] - engine.op_vals_arr[op]);
                const auto row = (size_t(diagonal[block]) * nv + nv - 1) * nv;
                for (size_t v = 0; v < nv; ++v)
                    values[row + v] += coefficient * engine.op_ders_arr[op * nv + v];
            }
        }
    }
};
} // namespace

void pybind_pipe_heat(py::module_& m)
{
    using namespace darts_pipe;
    py::enum_<semi_analytical_lateral_heat_exchange_time_function>(m, "pipe_semi_analytical_lateral_heat_exchange_time_function")
        .value("RAMEY", semi_analytical_lateral_heat_exchange_time_function::ramey)
        .value("CHIU_THAKUR", semi_analytical_lateral_heat_exchange_time_function::chiu_thakur)
        .value("ZHANG", semi_analytical_lateral_heat_exchange_time_function::zhang);
    py::class_<formation_heat>(m, "pipe_formation_heat")
        .def(py::init<const std::array<heat_array, 4>&, double, double, double, semi_analytical_lateral_heat_exchange_time_function, const py::iterable&>())
        .def("evaluate", &formation_heat::evaluate)
        .def("apply", &formation_heat::apply);
}
