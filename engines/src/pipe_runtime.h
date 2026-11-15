#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "evaluator_iface.h"
#include "pipe_correlations.h"
#include "pipe_equipment.h"

namespace darts_pipe {

struct pipe_runtime_config {
    int n_vars = 0, n_phases = 0, n_components = 0, n_ops = 0;
    int pressure_variable = 0, pressure_operator = 0, density_operator = 0, saturation_operator = 0;
    int property_stride = 0;
    int control_property_segment = 0;
    std::vector<int> phase_indices, property_indices, block_ids, connection_ids;
    std::vector<double> distances, transport_distances, inclinations, perturbations;
    double area = 0.0, perimeter = 0.0, constant_ift = 0.0;
    bool enable_profile = true, enable_drift = true;
    bool exclude_control_properties = false, wang_friction = false, numerical_derivatives = false;
    bool thermal = false;
    drift_flux_parameters drift_flux;
};

struct pipe_history {
    std::vector<double> properties, density, mass_flux, mixture_velocity, gas_velocity, liquid_velocity;
    bool valid = false;
};

struct pipe_momentum_source {
    int segment = 0;
    double target = 0.0, duration = 0.0, molar_mass = 0.0, upstream_momentum = 0.0;
    bool upstream = false, injection = true;
};

struct pipe_pump_connection {
    size_t edge;
    incompressible_liquid_pump pump;
    double speed;
};

struct pipe_prescribed_injection {
    int segment;
    double target, duration, molar_mass, enthalpy;
    std::vector<double> composition;
};

struct pipe_compressor_connection {
    size_t interface;
    gas_compressor compressor;
    double speed, security_factor;
    operator_set_evaluator_iface* inlet_properties;
    std::vector<double> cached_input, cached_values;
};

// The runtime owns candidate, accepted and attempt buffers. Its property backend
// uses the same evaluator interface as the reservoir and interpolation engines.
class pipe_runtime {
    pipe_runtime_config config_;
    operator_set_evaluator_iface* property_evaluator_;
    operator_set_evaluator_iface* ift_evaluator_ = nullptr;
    pipe_history accepted_, candidate_, previous_;
    std::vector<pipe_momentum_source> sources_;
    std::vector<pipe_prescribed_injection> injections_;
    std::vector<pipe_pump_connection> pumps_;
    std::vector<pipe_compressor_connection> compressors_;
    std::vector<int> compressor_indices_;
    std::vector<int> pump_indices_;
    std::vector<double> equipment_power_, equipment_power_derivatives_, equipment_pressure_;
    std::vector<double> compressor_pressure_ratios_, compressor_temperature_ratios_, compressor_surge_volume_rates_;
    std::vector<double> raw_properties_, previous_faces_, current_faces_, segment_derivatives_;
    std::vector<double> profile_, drift_, left_transport_, right_transport_, weight_;
    std::vector<double> velocities_, velocity_derivatives_;
    std::vector<double> accepted_momentum_;
    std::vector<double> pressure_corrections_;
    double external_momentum_[2] = {0, 0}, external_distance_[2] = {0, 0};
    bool has_external_momentum_[2] = {false, false};
    // A controlled endpoint extrapolates outgoing phase momentum; -1 disables it.
    int outflow_boundary_segment_ = -1;
    std::vector<bool> plenum_segments_;
    bool attempt_ready_ = false;
    double attempt_dt_ = 0.0, attempt_time_ = 0.0;
    size_t accepted_steps_ = 0;

    size_t segments() const { return config_.block_ids.size(); }
    size_t faces() const { return segments() - 1; }
    size_t fields() const { return 6 + 2 * config_.n_components; }
    size_t raw_phase_stride() const { return 3 + config_.n_components; }
    static double& at(std::vector<double>& values, size_t field, size_t i, size_t n)
    { return values[field * n + i]; }
    static double at(const std::vector<double>& values, size_t field, size_t i, size_t n)
    { return values[field * n + i]; }
    double raw(size_t i, size_t phase, size_t field) const
    { return raw_properties_[i * config_.property_stride + config_.property_indices[phase * raw_phase_stride() + field]]; }

    void properties(const std::vector<double>& states, std::vector<double>& out);

    // For N segments, form N-1 faces. Density/viscosity use arithmetic means
    // when both sides contain a phase; composition uses density*holdup weights.
    // A phase present on one side uses that side. Absent liquid yields zeros;
    // absent gas on both sides uses the right segment's properties.
    void average_previous();

    double boundary_momentum(const pipe_momentum_source& source, double time) const;

    std::vector<double> accepted_interfacial_tension() const;

    void prepare_attempt(const std::vector<double>& old_states, double seconds, double time);

    // Read local derivatives using explicit global block IDs. Face rows
    // contain left-segment variables then right-segment variables; avoid
    // expanding them into a dense whole-pipe Jacobian.
    void property_derivatives(const std::vector<double>& operators);

    void current(const std::vector<double>& states, bool differentiate, const std::vector<double>& operators);

public:
    pipe_runtime(pipe_runtime_config config, operator_set_evaluator_iface* evaluator);

    void set_interfacial_tension(operator_set_evaluator_iface* evaluator);

    const pipe_runtime_config& config() const { return config_; }
    const pipe_history& candidate() const { return candidate_; }
    const std::vector<double>& phase_velocities() const { return velocities_; }
    const std::vector<double>& phase_velocity_derivatives() const { return velocity_derivatives_; }
    const std::vector<double>& profile() const { return profile_; }
    const std::vector<double>& drift() const { return drift_; }
    const std::vector<double>& face_properties() const { return current_faces_; }
    const std::vector<double>& equipment_power() const { return equipment_power_; }
    const std::vector<double>& equipment_power_derivatives() const { return equipment_power_derivatives_; }
    const std::vector<double>& equipment_pressure() const { return equipment_pressure_; }
    const std::vector<double>& compressor_pressure_ratios() const { return compressor_pressure_ratios_; }
    const std::vector<double>& compressor_temperature_ratios() const { return compressor_temperature_ratios_; }
    const std::vector<double>& compressor_surge_volume_rates() const { return compressor_surge_volume_rates_; }
    const std::vector<pipe_pump_connection>& pumps() const { return pumps_; }
    const std::vector<pipe_compressor_connection>& compressors() const { return compressors_; }
    std::vector<size_t> equipment_edges() const;
    size_t accepted_steps() const { return accepted_steps_; }

    double accepted_momentum(size_t edge) const;

    const std::vector<double>& left_transport() const { return left_transport_; }
    const std::vector<double>& right_transport() const { return right_transport_; }

    void set_plenum_segment(int segment);

    void set_external_momentum(int side, double momentum, double distance);

    void set_outflow_boundary(int segment);

    void clear_sources();

    bool has_prescribed_injection(size_t segment) const;

    void add_prescribed_injection(int segment, double target, double duration,
                                  std::vector<double> composition, double molar_mass, double enthalpy);

    std::vector<double> prescribed_injection_residual(double time, const std::vector<double>& potential) const;

    void add_pump(int edge, incompressible_liquid_pump pump, double speed);

    void add_compressor(int interface, gas_compressor compressor, double speed,
                        operator_set_evaluator_iface* inlet_properties, double security_factor = 1.0);

    void add_source(int segment, double target, double duration, double molar_mass,
                    bool upstream, double upstream_momentum, bool injection);

    void reset();

    void accept();

    void evaluate(const std::vector<double>& old_states, const std::vector<double>& states,
                  double dt_days, double time_days, int iteration, bool update_attempt,
                  bool derivatives, const std::vector<double>& operators,
                  const std::vector<double>& pressure_corrections = {});
};

} // namespace darts_pipe
