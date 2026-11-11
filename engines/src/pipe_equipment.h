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
                              double reference_speed, double gravity, double rated_flow = 0,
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
    fixed_speed_gas_compressor(tabulated_curve ratio, tabulated_curve efficiency);

    std::pair<double, double> flow_interval() const;

    std::pair<double, double> characteristic(double q) const;

    compressor_connection_result solve(double base_flux, double face_density,
                                      double inlet_pressure, double area, double pressure_weight) const;
};

// h_is must come from h(p_out, s_in, z) in an EOS, all enthalpies in J/kg.
compressor_work_result isentropic_compressor_work(
    double mass_rate, double inlet_h, double outlet_h_is, double efficiency);

} // namespace darts_pipe
