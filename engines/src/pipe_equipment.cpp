#include "pipe_equipment.h"
#include <limits>

namespace darts_pipe {

namespace {

std::pair<double, double> evaluate_suter(const tabulated_curve& curve, double q, double rated_flow)
{
    const double v = q / rated_flow;
    const double angle = std::atan(v);
    auto value = curve.evaluate(angle);
    if (angle == curve.abscissa.front()) value.first = curve.ordinate.front();
    if (angle == curve.abscissa.back()) value.first = curve.ordinate.back();
    return {value.first * (1 + v * v), (2 * v * value.first + value.second) / rated_flow};
}

bool suter_head_nonincreasing(const tabulated_curve& curve, double rated_flow, double lower, double upper)
{
    for (size_t i = 1; i < curve.abscissa.size(); ++i) {
        const double left = std::max(lower / rated_flow, std::tan(curve.abscissa[i - 1]));
        const double right = std::min(upper / rated_flow, std::tan(curve.abscissa[i]));
        if (right <= left) continue;
        const double slope = (curve.ordinate[i] - curve.ordinate[i - 1])
            / (curve.abscissa[i] - curve.abscissa[i - 1]);
        auto ordinate = [&](double v) {
            return curve.ordinate[i - 1] + slope * (std::atan(v) - curve.abscissa[i - 1]);
        };
        auto derivative = [&](double v) { return 2 * v * ordinate(v) + slope; };
        const double tolerance = 64 * std::numeric_limits<double>::epsilon()
            * std::max(1.0, std::max(std::fabs(curve.ordinate[i - 1]), std::fabs(curve.ordinate[i])));
        if (std::max(derivative(left), derivative(right)) > tolerance) return false;
        if (slope >= 0) continue;
        // For a decreasing Suter ordinate, the head derivative is concave in v.
        auto curvature = [&](double v) { return 2 * ordinate(v) + 2 * v * slope / (1 + v * v); };
        if (curvature(left) <= 0 || curvature(right) >= 0) continue;
        double lo = left, hi = right;
        for (int iteration = 0; iteration < 60; ++iteration) {
            const double mid = lo + (hi - lo) / 2;
            if (curvature(mid) > 0) lo = mid;
            else hi = mid;
        }
        if (derivative(lo + (hi - lo) / 2) > tolerance) return false;
    }
    return true;
}

} // namespace

tabulated_curve::tabulated_curve(std::vector<double> x, std::vector<double> y)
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

std::pair<double, double> tabulated_curve::evaluate(double x) const
{
    if (!std::isfinite(x) || x < abscissa.front() || x > abscissa.back())
        throw std::out_of_range("Operating point is outside the equipment curve");
    const auto upper = std::upper_bound(abscissa.begin(), abscissa.end(), x);
    const auto i = std::min(size_t(upper - abscissa.begin() - 1), abscissa.size() - 2);
    const double slope = (ordinate[i + 1] - ordinate[i]) / (abscissa[i + 1] - abscissa[i]);
    return {ordinate[i] + slope * (x - abscissa[i]), slope};
}

double incompressible_liquid_pump::reduced_flow(const tabulated_curve& curve, double q, double ratio)
{
    // Preserve exact scaled endpoints when multiply/divide round differently.
    if (q == ratio * curve.abscissa.front()) return curve.abscissa.front();
    if (q == ratio * curve.abscissa.back()) return curve.abscissa.back();
    return q / ratio;
}

std::pair<double, double> incompressible_liquid_pump::flow_interval(double speed) const
{
    const double ratio = speed / reference_speed_;
    return {ratio * std::max(0.0, std::max(head_.abscissa.front(), efficiency_.abscissa.front())),
            ratio * std::min(head_.abscissa.back(), efficiency_.abscissa.back())};
}

bool incompressible_liquid_pump::nonincreasing_head() const
{
    return head_nonincreasing_;
}

double incompressible_liquid_pump::suter_reduced_flow(double q, double ratio) const
{
    const auto bounds = flow_interval(reference_speed_);
    if (q < ratio * bounds.first || q > ratio * bounds.second)
        throw std::out_of_range("Operating point is outside the equipment curve");
    if (q == ratio * bounds.first) return bounds.first;
    if (q == ratio * bounds.second) return bounds.second;
    return q / ratio;
}

std::pair<double, double> incompressible_liquid_pump::pressure_rise(double q, double density, double speed) const
{
    const double ratio = speed / reference_speed_;
    const auto head = interpolation_ == pump_curve_interpolation::SUTER
        ? evaluate_suter(*suter_head_, suter_reduced_flow(q, ratio), rated_flow_)
        : head_.evaluate(reduced_flow(head_, q, ratio));
    return {density * gravity_ * ratio * ratio * head.first,
            density * gravity_ * ratio * head.second};
}

incompressible_liquid_pump::incompressible_liquid_pump(tabulated_curve head, tabulated_curve efficiency,
                          double reference_speed, double gravity, double rated_flow, pump_curve_interpolation interpolation)
    : head_(std::move(head)), efficiency_(std::move(efficiency)),
      reference_speed_(reference_speed), gravity_(gravity), rated_flow_(rated_flow),
      interpolation_(interpolation), head_nonincreasing_(true)
{
    if (!std::isfinite(reference_speed) || reference_speed <= 0
        || !std::isfinite(gravity) || gravity <= 0)
        throw std::invalid_argument("Pump reference speed and gravity must be positive and finite");
    for (double h : head_.ordinate)
        if (h < 0) throw std::invalid_argument("Pump head must be nonnegative");
    for (double eta : efficiency_.ordinate)
        if (eta <= 0 || eta > 1) throw std::invalid_argument("Pump efficiency must be in (0, 1]");
    if (!std::isfinite(rated_flow_) || rated_flow_ < 0
        || (interpolation_ == pump_curve_interpolation::SUTER && rated_flow_ == 0))
        throw std::invalid_argument("Suter pump interpolation requires a positive finite rated_flow [m3/s]");
    const auto bounds = flow_interval(reference_speed_);
    if (bounds.first >= bounds.second)
        throw std::invalid_argument("Pump curves require a common forward-flow interval");
    if (interpolation_ == pump_curve_interpolation::LINEAR) {
        for (size_t i = 1; i < head_.ordinate.size(); ++i)
            if (head_.ordinate[i] > head_.ordinate[i - 1]) head_nonincreasing_ = false;
        return;
    }
    for (double q : head_.abscissa)
        if (q < 0) throw std::invalid_argument("Suter pump curves require nonnegative flow points");
    for (double q : efficiency_.abscissa)
        if (q < 0) throw std::invalid_argument("Suter pump curves require nonnegative flow points");
    std::vector<double> angles, values;
    for (size_t i = 0; i < head_.abscissa.size(); ++i) {
        const double v = head_.abscissa[i] / rated_flow_;
        if (!std::isfinite(v * v))
            throw std::invalid_argument("Suter rated_flow normalization exceeds the finite numeric range");
        angles.push_back(std::atan(v));
        values.push_back(head_.ordinate[i] / (1 + v * v));
    }
    suter_head_.emplace(std::move(angles), std::move(values));
    // At fixed reference speed, torque and power differ by a constant factor.
    // Interpolate power per density to avoid introducing an arbitrary rated density.
    std::vector<double> flow = {bounds.first, bounds.second};
    for (const auto* curve : {&head_, &efficiency_})
        for (double q : curve->abscissa)
            if (q > bounds.first && q < bounds.second) flow.push_back(q);
    std::sort(flow.begin(), flow.end());
    flow.erase(std::unique(flow.begin(), flow.end()), flow.end());
    angles.clear(); values.clear();
    bool has_head = false, has_power = false;
    for (double q : flow) {
        const double v = q / rated_flow_;
        const double h = evaluate_suter(*suter_head_, q, rated_flow_).first;
        has_head = has_head || h > 0;
        has_power = has_power || (q > 0 && h > 0);
        angles.push_back(std::atan(v));
        values.push_back(gravity_ * q * h / (efficiency_.evaluate(q).first * (1 + v * v)));
    }
    if (has_head && !has_power)
        throw std::invalid_argument("Suter power requires a positive-flow point with positive head");
    suter_power_per_density_.emplace(std::move(angles), std::move(values));
    head_nonincreasing_ = suter_head_nonincreasing(*suter_head_, rated_flow_, bounds.first, bounds.second);
}

liquid_pump_result incompressible_liquid_pump::evaluate(double q, double density, double speed) const
{
    if (!std::isfinite(q) || q < 0 || !std::isfinite(density) || density <= 0
        || !std::isfinite(speed) || speed <= 0)
        throw std::invalid_argument("Pump requires forward flow, positive liquid density and running speed");
    const double a = speed / reference_speed_;
    if (interpolation_ == pump_curve_interpolation::SUTER) {
        const double flow = suter_reduced_flow(q, a);
        const auto h = evaluate_suter(*suter_head_, flow, rated_flow_);
        const auto power = evaluate_suter(*suter_power_per_density_, flow, rated_flow_);
        // The zero-flow energy limit is finite for the head/efficiency input curves.
        const double work = flow == 0 ? power.second : power.first / flow;
        double work_q = flow == 0 ? 0 : (power.second - work) / flow;
        const double v = flow / rated_flow_;
        if (suter_power_per_density_->abscissa.front() == 0 && v < 1e-3
            && std::atan(v) < suter_power_per_density_->abscissa[1]) {
            // Differentiate (1 + v^2) atan(v) / v without cancellation near zero.
            const double slope = suter_power_per_density_->ordinate[1] / suter_power_per_density_->abscissa[1];
            const double square = v * v;
            work_q = slope / (rated_flow_ * rated_flow_) * v
                * (4.0 / 3 + square * (-8.0 / 15 + square * (12.0 / 35 - square * 16.0 / 63)));
        }
        const double dp = density * gravity_ * a * a * h.first;
        return {dp, density * a * a * a * power.first, a * a * work,
            {density * gravity_ * a * h.second, gravity_ * a * a * h.first,
                density * gravity_ * a * (2 * h.first - flow * h.second) / reference_speed_},
            {density * a * a * power.second, a * a * a * power.first,
                density * a * a * (3 * power.first - flow * power.second) / reference_speed_},
            {a * work_q, 0, a * (2 * work - flow * work_q) / reference_speed_}};
    }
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

namespace {
size_t compressor_interval(const std::vector<double>& axis, double value)
{
    if (!std::isfinite(value) || value < axis.front() || value > axis.back())
        throw std::domain_error("Compressor operating point outside the supplied map");
    return std::min(size_t(std::upper_bound(axis.begin(), axis.end(), value) - axis.begin() - 1), axis.size() - 2);
}
}

gas_compressor::gas_compressor(std::vector<double> mass_rates, std::vector<double> speeds,
    std::vector<std::vector<double>> pressure_ratios, std::vector<std::vector<double>> temperature_ratios,
    std::vector<double> surge_mass_rates, double reference_temperature, double reference_pressure)
    : mass_rates_(std::move(mass_rates)), speeds_(std::move(speeds)),
      pressure_ratios_(std::move(pressure_ratios)), temperature_ratios_(std::move(temperature_ratios)),
      surge_(speeds_, std::move(surge_mass_rates)),
      reference_temperature_(reference_temperature), reference_pressure_(reference_pressure)
{
    // Reuse curve validation for finite, strictly increasing axes.
    tabulated_curve(mass_rates_, mass_rates_);
    if (mass_rates_.front() < 0 || speeds_.front() <= 0
        || !std::isfinite(reference_temperature_) || reference_temperature_ <= 0
        || !std::isfinite(reference_pressure_) || reference_pressure_ <= 0)
        throw std::invalid_argument("Invalid compressor map axes or reference conditions");
    for (const auto* table : {&pressure_ratios_, &temperature_ratios_}) {
        if (table->size() != mass_rates_.size())
            throw std::invalid_argument("Compressor map rows must match the mass-flow axis");
        for (const auto& row : *table) {
            if (row.size() != speeds_.size())
                throw std::invalid_argument("Compressor map columns must match the speed axis");
            for (double value : row)
                if (!std::isfinite(value) || value < 1)
                    throw std::invalid_argument("Compressor pressure and temperature ratios must be at least one");
        }
    }
    for (size_t i = 1; i < mass_rates_.size(); ++i)
        for (size_t j = 0; j < speeds_.size(); ++j)
            if (pressure_ratios_[i][j] > pressure_ratios_[i - 1][j])
                throw std::invalid_argument("Compressor pressure ratio must be nonincreasing with flow");
    for (double flow : surge_.ordinate)
        if (flow < mass_rates_.front() || flow > mass_rates_.back())
            throw std::invalid_argument("Compressor surge flow must lie inside the map");
}

double gas_compressor::map_speed(double corrected_speed) const
{
    const double lookup_speed = std::min(corrected_speed, speeds_.back());
    compressor_interval(speeds_, lookup_speed);
    return lookup_speed;
}

double gas_compressor::interpolate(const std::vector<std::vector<double>>& table, double flow, double speed) const
{
    const auto i = compressor_interval(mass_rates_, flow), j = compressor_interval(speeds_, speed);
    const double a = (flow - mass_rates_[i]) / (mass_rates_[i + 1] - mass_rates_[i]);
    const double b = (speed - speeds_[j]) / (speeds_[j + 1] - speeds_[j]);
    const double lower = (1 - a) * table[i][j] + a * table[i + 1][j];
    const double upper = (1 - a) * table[i][j + 1] + a * table[i + 1][j + 1];
    return (1 - b) * lower + b * upper;
}

std::pair<double, double> gas_compressor::characteristic(double mass_rate, double inlet_pressure,
                                                        double inlet_temperature, double speed) const
{
    if (!std::isfinite(mass_rate) || mass_rate < 0 || !std::isfinite(inlet_pressure) || inlet_pressure <= 0
        || !std::isfinite(inlet_temperature) || inlet_temperature <= 0 || !std::isfinite(speed) || speed <= 0)
        throw std::invalid_argument("Invalid forward compressor operating point");
    const double root_theta = std::sqrt(inlet_temperature / reference_temperature_);
    const double flow = mass_rate * root_theta * reference_pressure_ / inlet_pressure;
    const double reduced_speed = map_speed(speed / root_theta);
    return {interpolate(pressure_ratios_, flow, reduced_speed), interpolate(temperature_ratios_, flow, reduced_speed)};
}

compressor_connection_result gas_compressor::solve(double base_flux, double face_density, double inlet_pressure,
    double inlet_temperature, double inlet_density, double area, double pressure_weight,
    double speed, double security_factor) const
{
    if (!std::isfinite(base_flux) || !std::isfinite(face_density) || face_density <= 0
        || !std::isfinite(inlet_density) || inlet_density <= 0
        || !std::isfinite(area) || area <= 0 || !std::isfinite(pressure_weight) || pressure_weight <= 0
        || !std::isfinite(security_factor) || security_factor < 1)
        throw std::invalid_argument("Invalid compressor momentum operating point or security factor");
    if (!std::isfinite(inlet_pressure) || inlet_pressure <= 0
        || !std::isfinite(inlet_temperature) || inlet_temperature <= 0 || !std::isfinite(speed) || speed <= 0)
        throw std::invalid_argument("Invalid forward compressor operating point");
    const double root_theta = std::sqrt(inlet_temperature / reference_temperature_);
    const double scale = inlet_pressure / reference_pressure_ / root_theta;
    const double lookup_speed = map_speed(speed / root_theta);
    if (!std::isfinite(scale) || scale <= 0) throw std::domain_error("Invalid compressor map scaling");
    double lo = mass_rates_.front(), hi = mass_rates_.back();
    // Momentum uses face density; the map and energy use the transported inlet mass rate.
    auto residual = [&](double corrected_flow) {
        const double ratio = interpolate(pressure_ratios_, corrected_flow, lookup_speed);
        return face_density * corrected_flow * scale / (inlet_density * area)
            - base_flux - pressure_weight * inlet_pressure * (ratio - 1);
    };
    if (residual(lo) > 0 || residual(hi) < 0)
        throw std::domain_error("No forward compressor operating point inside the supplied map");
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double mid = lo + (hi - lo) / 2;
        if (mid == lo || mid == hi) break;
        if (residual(mid) > 0) hi = mid;
        else lo = mid;
    }
    const double corrected_flow = lo + (hi - lo) / 2;
    const double mass_rate = corrected_flow * scale;
    const double ratio = interpolate(pressure_ratios_, corrected_flow, lookup_speed);
    const double temperature_ratio = interpolate(temperature_ratios_, corrected_flow, lookup_speed);
    const double work = polytropic_compressor_work(inlet_pressure, inlet_density, ratio, temperature_ratio);
    return {face_density * mass_rate / (inlet_density * area), mass_rate, mass_rate / inlet_density, inlet_pressure * (ratio - 1),
        inlet_pressure * ratio, ratio, temperature_ratio, work, mass_rate * work,
        security_factor * surge_.evaluate(lookup_speed).first * scale / inlet_density};
}

pump_connection_result solve_pump_connection(const incompressible_liquid_pump& pump,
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

double polytropic_compressor_work(double inlet_pressure, double inlet_density,
                                 double pressure_ratio, double temperature_ratio)
{
    if (!std::isfinite(inlet_pressure) || inlet_pressure <= 0 || !std::isfinite(inlet_density) || inlet_density <= 0
        || !std::isfinite(pressure_ratio) || pressure_ratio < 1
        || !std::isfinite(temperature_ratio) || temperature_ratio < 1
        || (pressure_ratio == 1 && temperature_ratio != 1))
        throw std::invalid_argument("Invalid polytropic compressor work state");
    const double log_temperature = std::log1p(temperature_ratio - 1);
    // expm1(x)/x retains the isothermal limit as the mapped temperature ratio tends to one.
    const double factor = std::fabs(log_temperature) < 1e-6
        ? 1 + log_temperature / 2 + log_temperature * log_temperature / 6
        : std::expm1(log_temperature) / log_temperature;
    return inlet_pressure / inlet_density * std::log1p(pressure_ratio - 1) * factor;
}

} // namespace darts_pipe
