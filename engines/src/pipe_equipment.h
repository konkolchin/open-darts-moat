#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace darts_pipe {

// Curves reject extrapolation; slopes at interior curve points use the right interval.
class tabulated_curve {
public:
    std::vector<double> abscissa, ordinate;

    tabulated_curve(std::vector<double> x, std::vector<double> y);

    std::pair<double, double> evaluate(double x) const;
};

struct liquid_pump_result {
    double pressure_rise, fluid_power, enthalpy_rise;
    // Partial derivatives with respect to inlet Q [m3/s], density [kg/m3], speed.
    std::vector<double> pressure_derivatives, power_derivatives, enthalpy_derivatives;
};

enum class pump_curve_interpolation { LINEAR, SUTER };

// Incompressible liquid approximation. All shaft losses represented by eta
// enter the fluid; external motor losses require an independent heat model.
class incompressible_liquid_pump {
    tabulated_curve head_, efficiency_;
    std::optional<tabulated_curve> suter_head_, suter_power_per_density_;
    double reference_speed_, gravity_, rated_flow_;
    pump_curve_interpolation interpolation_;
    bool head_nonincreasing_;
    static double reduced_flow(const tabulated_curve& curve, double q, double ratio);
    double suter_reduced_flow(double q, double ratio) const;
public:
    std::pair<double, double> flow_interval(double speed) const;

    bool nonincreasing_head() const;

    std::pair<double, double> pressure_rise(double q, double density, double speed) const;

    incompressible_liquid_pump(tabulated_curve head, tabulated_curve efficiency,
                              double reference_speed, double gravity, double rated_flow = 0.0,
                              pump_curve_interpolation interpolation = pump_curve_interpolation::SUTER);

    liquid_pump_result evaluate(double q, double density, double speed) const;
};

struct pump_connection_result {
    double mass_flux, volume_rate, pressure_rise, fluid_power;
    // Partials with respect to base mass flux, face density and inlet density.
    std::vector<double> flux_derivatives, power_derivatives;
};

// Eliminate the local pump flow from J = J_base + (weight / dx) * dp(Q).
// A nonincreasing head curve makes this scalar equation strictly monotone.
pump_connection_result solve_pump_connection(const incompressible_liquid_pump& pump,
    double base_flux, double face_density, double inlet_density, double area, double pressure_weight, double speed);

struct compressor_connection_result {
    double mass_flux, mass_rate, volume_rate, pressure_rise, discharge_pressure;
    double pressure_ratio, temperature_ratio, specific_work, fluid_power, surge_volume_rate;
};

// Rectangular reduced-mass-flow/reduced-speed maps, with SI inlet conditions.
// Table rows follow mass flow; columns follow speed. Above the highest speed,
// map values stay on that curve. Lower speeds and out-of-range flows are rejected.
class gas_compressor {
    std::vector<double> mass_rates_, speeds_;
    std::vector<std::vector<double>> pressure_ratios_, temperature_ratios_;
    tabulated_curve surge_;
    double reference_temperature_, reference_pressure_;
    double map_speed(double corrected_speed) const;
    double interpolate(const std::vector<std::vector<double>>& table, double flow, double speed) const;
public:
    gas_compressor(std::vector<double> mass_rates, std::vector<double> speeds,
                   std::vector<std::vector<double>> pressure_ratios,
                   std::vector<std::vector<double>> temperature_ratios,
                   std::vector<double> surge_mass_rates,
                   double reference_temperature = 288.0, double reference_pressure = 101300.0);

    // Returns pressure and temperature ratios at actual mass rate [kg/s], Pa, K and rpm.
    std::pair<double, double> characteristic(double mass_rate, double inlet_pressure,
                                           double inlet_temperature, double speed) const;

    compressor_connection_result solve(double base_flux, double face_density, double inlet_pressure,
        double inlet_temperature, double inlet_density, double area, double pressure_weight,
        double speed, double security_factor = 1.0) const;
};

// Polytropic specific work [J/kg], using absolute Pa, kg/m3 and mapped ratios.
double polytropic_compressor_work(double inlet_pressure, double inlet_density,
                                 double pressure_ratio, double temperature_ratio);

} // namespace darts_pipe
