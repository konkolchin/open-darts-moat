#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace darts_pipe {

// Curves reject extrapolation; slopes at interior knots use the right interval.
class tabulated_curve {
public:
    std::vector<double> abscissa, ordinate;

    tabulated_curve(std::vector<double> x, std::vector<double> y)
        : abscissa(std::move(x)), ordinate(std::move(y))
    {
        if (abscissa.size() < 2 || abscissa.size() != ordinate.size())
            throw std::invalid_argument("Equipment curve needs at least two matching points");
        for (size_t i = 0; i < abscissa.size(); ++i) {
            if (!std::isfinite(abscissa[i]) || !std::isfinite(ordinate[i])
                || (i && abscissa[i] <= abscissa[i - 1]))
                throw std::invalid_argument("Equipment curve points must be finite and strictly ordered");
        }
    }

    std::pair<double, double> evaluate(double x) const
    {
        if (!std::isfinite(x) || x < abscissa.front() || x > abscissa.back())
            throw std::out_of_range("Operating point is outside the equipment curve");
        const auto upper = std::upper_bound(abscissa.begin(), abscissa.end(), x);
        const auto i = std::min(size_t(upper - abscissa.begin() - 1), abscissa.size() - 2);
        const double slope = (ordinate[i + 1] - ordinate[i]) / (abscissa[i + 1] - abscissa[i]);
        return {ordinate[i] + slope * (x - abscissa[i]), slope};
    }
};

struct liquid_pump_result {
    double pressure_rise, fluid_power, enthalpy_rise;
    // Partial derivatives with respect to inlet Q [m3/s], density [kg/m3], speed.
    std::vector<double> pressure_derivatives, power_derivatives, enthalpy_derivatives;
};

// Incompressible liquid approximation. All shaft losses represented by eta
// enter the fluid; external motor losses require an independent heat model.
class incompressible_liquid_pump {
    tabulated_curve head_, efficiency_;
    double reference_speed_, gravity_;
    static double reduced_flow(const tabulated_curve& curve, double q, double ratio)
    {
        // Preserve exact scaled endpoints when multiply/divide round differently.
        if (q == ratio * curve.abscissa.front()) return curve.abscissa.front();
        if (q == ratio * curve.abscissa.back()) return curve.abscissa.back();
        return q / ratio;
    }
public:
    std::pair<double, double> flow_interval(double speed) const
    {
        const double ratio = speed / reference_speed_;
        return {ratio * std::max(0.0, std::max(head_.abscissa.front(), efficiency_.abscissa.front())),
                ratio * std::min(head_.abscissa.back(), efficiency_.abscissa.back())};
    }

    bool nonincreasing_head() const
    {
        for (size_t i = 1; i < head_.ordinate.size(); ++i)
            if (head_.ordinate[i] > head_.ordinate[i - 1]) return false;
        return true;
    }

    std::pair<double, double> pressure_rise(double q, double density, double speed) const
    {
        const double ratio = speed / reference_speed_;
        const auto head = head_.evaluate(reduced_flow(head_, q, ratio));
        return {density * gravity_ * ratio * ratio * head.first,
                density * gravity_ * ratio * head.second};
    }

    incompressible_liquid_pump(tabulated_curve head, tabulated_curve efficiency,
                              double reference_speed, double gravity)
        : head_(std::move(head)), efficiency_(std::move(efficiency)),
          reference_speed_(reference_speed), gravity_(gravity)
    {
        if (!std::isfinite(reference_speed) || reference_speed <= 0
            || !std::isfinite(gravity) || gravity <= 0)
            throw std::invalid_argument("Pump reference speed and gravity must be positive and finite");
        for (double h : head_.ordinate)
            if (h < 0) throw std::invalid_argument("Pump head must be nonnegative");
        for (double eta : efficiency_.ordinate)
            if (eta <= 0 || eta > 1) throw std::invalid_argument("Pump efficiency must be in (0, 1]");
    }

    liquid_pump_result evaluate(double q, double density, double speed) const
    {
        if (!std::isfinite(q) || q < 0 || !std::isfinite(density) || density <= 0
            || !std::isfinite(speed) || speed <= 0)
            throw std::invalid_argument("Pump requires forward flow, positive liquid density and running speed");
        const double a = speed / reference_speed_;
        const auto h = head_.evaluate(reduced_flow(head_, q, a));
        const auto eta = efficiency_.evaluate(reduced_flow(efficiency_, q, a));
        const double head = a * a * h.first;
        const double hq = a * h.second;
        const double hn = (2 * a * h.first - q * h.second) / reference_speed_;
        const double eq = eta.second / a;
        const double en = -eta.second * q / (a * a * reference_speed_);
        const double dp = density * gravity_ * head;
        const double dh = gravity_ * head / eta.first;
        const double dhq = gravity_ * (hq / eta.first - head * eq / (eta.first * eta.first));
        const double dhn = gravity_ * (hn / eta.first - head * en / (eta.first * eta.first));
        return {dp, density * q * dh, dh,
            {density * gravity_ * hq, gravity_ * head, density * gravity_ * hn},
            {density * (dh + q * dhq), q * dh, density * q * dhn},
            {dhq, 0, dhn}};
    }
};

struct pump_connection_result {
    double mass_flux, volume_rate, pressure_rise, fluid_power;
    // Partials with respect to base mass flux, face density and inlet density.
    std::vector<double> flux_derivatives, power_derivatives;
};

// Eliminate the local pump flow from J = J_base + (weight / dx) * dp(Q).
// A nonincreasing head curve makes this scalar equation strictly monotone.
inline pump_connection_result solve_pump_connection(const incompressible_liquid_pump& pump,
    double base_flux, double face_density, double inlet_density, double area, double pressure_weight, double speed)
{
    if (!std::isfinite(base_flux) || !std::isfinite(face_density) || face_density <= 0
        || !std::isfinite(inlet_density) || inlet_density <= 0 || !std::isfinite(area) || area <= 0
        || !std::isfinite(pressure_weight) || pressure_weight <= 0 || !std::isfinite(speed) || speed <= 0
        || !pump.nonincreasing_head())
        throw std::invalid_argument("Pump coupling requires positive geometry/speed and a nonincreasing head curve");
    auto interval = pump.flow_interval(speed);
    double lo = interval.first, hi = interval.second;
    if (hi < lo) throw std::invalid_argument("Pump curves have no common forward-flow interval");
    auto residual = [&](double q) {
        return face_density * q / area - base_flux - pressure_weight * pump.pressure_rise(q, inlet_density, speed).first;
    };
    if (residual(lo) > 0 || residual(hi) < 0)
        throw std::domain_error("No forward pump operating point inside the supplied curve range");
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = lo + (hi - lo) / 2;
        if (mid == lo || mid == hi) break;
        if (residual(mid) > 0) hi = mid;
        else lo = mid;
    }
    const double q = lo + (hi - lo) / 2;
    const auto value = pump.evaluate(q, inlet_density, speed);
    const double denominator = face_density / area - pressure_weight * value.pressure_derivatives[0];
    const double dq[] = {1 / denominator, -q / (area * denominator),
                         pressure_weight * value.pressure_derivatives[1] / denominator};
    pump_connection_result result{face_density * q / area, q, value.pressure_rise, value.fluid_power, {}, {}};
    for (int j = 0; j < 3; ++j) {
        result.flux_derivatives.push_back(face_density / area * dq[j] + (j == 1 ? q / area : 0));
        result.power_derivatives.push_back(value.power_derivatives[0] * dq[j] + (j == 2 ? value.power_derivatives[1] : 0));
    }
    return result;
}

struct compressor_work_result {
    double outlet_enthalpy, fluid_power;
    // Partials with respect to mass rate, inlet h, isentropic outlet h, eta.
    std::vector<double> enthalpy_derivatives, power_derivatives;
};

struct compressor_connection_result {
    double mass_flux, volume_rate, pressure_rise, discharge_pressure, efficiency;
};

// Actual inlet-volume curves at one prescribed speed and stated inlet domain.
// No liquid-pump affinity or ideal-gas correction is implied for gas equipment.
class fixed_speed_gas_compressor {
    tabulated_curve ratio_, efficiency_;
public:
    fixed_speed_gas_compressor(tabulated_curve ratio, tabulated_curve efficiency)
        : ratio_(std::move(ratio)), efficiency_(std::move(efficiency))
    {
        for (size_t i = 0; i < ratio_.ordinate.size(); ++i)
            if (ratio_.ordinate[i] < 1 || (i && ratio_.ordinate[i] > ratio_.ordinate[i - 1]))
                throw std::invalid_argument("Compressor pressure ratio must be at least one and nonincreasing");
        for (double eta : efficiency_.ordinate)
            if (eta <= 0 || eta > 1) throw std::invalid_argument("Compressor efficiency must be in (0, 1]");
        const auto bounds = flow_interval();
        if (bounds.first >= bounds.second)
            throw std::invalid_argument("Compressor curves require a common forward-flow interval");
    }

    std::pair<double, double> flow_interval() const
    {
        return {std::max(0.0, std::max(ratio_.abscissa.front(), efficiency_.abscissa.front())),
                std::min(ratio_.abscissa.back(), efficiency_.abscissa.back())};
    }

    std::pair<double, double> characteristic(double q) const
    { return {ratio_.evaluate(q).first, efficiency_.evaluate(q).first}; }

    compressor_connection_result solve(double base_flux, double face_density,
                                      double inlet_pressure, double area, double pressure_weight) const
    {
        if (!std::isfinite(base_flux) || !std::isfinite(face_density) || face_density <= 0
            || !std::isfinite(inlet_pressure) || inlet_pressure <= 0 || !std::isfinite(area) || area <= 0
            || !std::isfinite(pressure_weight) || pressure_weight <= 0)
            throw std::invalid_argument("Invalid compressor momentum operating point");
        auto bounds = flow_interval();
        double lo = bounds.first, hi = bounds.second;
        auto residual = [&](double q) {
            return face_density * q / area - base_flux
                - pressure_weight * inlet_pressure * (ratio_.evaluate(q).first - 1);
        };
        if (residual(lo) > 0 || residual(hi) < 0)
            throw std::domain_error("No forward compressor operating point inside the supplied curve range");
        for (int iteration = 0; iteration < 80; ++iteration) {
            const double mid = lo + (hi - lo) / 2;
            if (mid == lo || mid == hi) break;
            if (residual(mid) > 0) hi = mid;
            else lo = mid;
        }
        const double q = lo + (hi - lo) / 2;
        const auto value = characteristic(q);
        return {face_density * q / area, q, inlet_pressure * (value.first - 1),
                inlet_pressure * value.first, value.second};
    }
};

// h_is must come from h(p_out, s_in, z) in an EOS, all enthalpies in J/kg.
inline compressor_work_result isentropic_compressor_work(
    double mass_rate, double inlet_h, double outlet_h_is, double efficiency)
{
    if (!std::isfinite(mass_rate) || mass_rate < 0 || !std::isfinite(inlet_h)
        || !std::isfinite(outlet_h_is) || !std::isfinite(efficiency)
        || efficiency <= 0 || efficiency > 1 || outlet_h_is < inlet_h)
        throw std::invalid_argument("Invalid forward compression operating point");
    const double work = (outlet_h_is - inlet_h) / efficiency;
    const double d_eta = -work / efficiency;
    return {inlet_h + work, mass_rate * work,
        {0, 1 - 1 / efficiency, 1 / efficiency, d_eta},
        {work, -mass_rate / efficiency, mass_rate / efficiency, mass_rate * d_eta}};
}

} // namespace darts_pipe
