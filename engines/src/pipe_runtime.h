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
    double area = 0, perimeter = 0, constant_ift = 0;
    bool enable_profile = true, enable_drift = true;
    bool exclude_control_properties = false, wang_friction = false, numerical_derivatives = false;
    bool thermal = false;
    drift_parameters drift;
};

struct pipe_history {
    std::vector<double> properties, density, mass_flux, mixture_velocity, gas_velocity, liquid_velocity;
    bool valid = false;
};

struct pipe_momentum_source {
    int segment = 0;
    double target = 0, duration = 0, molar_mass = 0, upstream_momentum = 0;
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
    size_t edge;
    fixed_speed_gas_compressor compressor;
    operator_set_evaluator_iface* thermodynamics;
    std::vector<double> molecular_weights, cached_input, cached_values;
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
    std::vector<double> raw_properties_, previous_faces_, current_faces_, segment_derivatives_;
    std::vector<double> profile_, drift_, left_transport_, right_transport_, weight_;
    std::vector<double> velocities_, velocity_derivatives_;
    std::vector<double> accepted_momentum_;
    double external_momentum_[2] = {0, 0}, external_distance_[2] = {0, 0};
    bool has_external_momentum_[2] = {false, false};
    std::vector<bool> plenum_segments_;
    bool attempt_ready_ = false;
    double attempt_dt_ = 0, attempt_time_ = 0;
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

    void properties(const std::vector<double>& states, std::vector<double>& out)
    {
        const size_t n = segments(), nc = config_.n_components;
        if (states.size() != n * config_.n_vars) throw std::invalid_argument("Pipe states have an inconsistent size");
        raw_properties_.assign(n * config_.property_stride, 0);
        if (property_evaluator_->evaluate_batch(states, int(n), raw_properties_, config_.property_stride) < 0)
            throw std::runtime_error("Pipe thermodynamic property evaluation failed");
        if (raw_properties_.size() != n * config_.property_stride)
            throw std::runtime_error("Pipe property evaluator changed its output size");
        out.assign(n * fields(), 0);
        for (size_t i = 0; i < n; ++i) {
            at(out, 0, i, n) = raw(i, 0, 0);
            at(out, 2, i, n) = raw(i, 0, 1);
            // Property viscosities are cP; all momentum calculations use Pa.s.
            at(out, 4, i, n) = raw(i, 0, 2) * 0.001;
            double liquid_mass = 0;
            for (size_t phase = 1; phase < config_.phase_indices.size(); ++phase) {
                const double s = raw(i, phase, 0), rho = raw(i, phase, 1);
                at(out, 1, i, n) += s;
                at(out, 3, i, n) += s * rho;
                at(out, 5, i, n) += s * raw(i, phase, 2) * 0.001;
                liquid_mass += s * rho;
                for (size_t c = 0; c < nc; ++c)
                    at(out, 6 + nc + c, i, n) += s * rho * raw(i, phase, 3 + c);
            }
            const double sl = at(out, 1, i, n);
            if (config_.phase_indices.size() == 2) {
                at(out, 3, i, n) = raw(i, 1, 1);
                at(out, 5, i, n) = raw(i, 1, 2) * 0.001;
            } else if (sl > 0) {
                at(out, 3, i, n) /= sl;
                at(out, 5, i, n) /= sl;
            }
            for (size_t c = 0; c < nc; ++c) {
                at(out, 6 + c, i, n) = raw(i, 0, 3 + c);
                at(out, 6 + nc + c, i, n) = config_.phase_indices.size() == 2 ? raw(i, 1, 3 + c)
                    : (sl > 0 ? at(out, 6 + nc + c, i, n) / liquid_mass : 0);
            }
            const double sg = at(out, 0, i, n), density_g = at(out, 2, i, n), density_l = at(out, 3, i, n);
            if (!std::isfinite(sg + sl) || sg + sl <= 0
                || (sg > 0 && (!std::isfinite(density_g) || density_g <= 0))
                || (sl > 0 && (!std::isfinite(density_l) || density_l <= 0)))
                throw std::runtime_error("Pipe property evaluation produced invalid mobile holdup or density");
        }
    }

    // For N segments, form N-1 faces. Density/viscosity use arithmetic means
    // when both sides contain a phase; composition uses density*holdup weights.
    // A phase present on one side uses that side. Absent liquid yields zeros;
    // absent gas on both sides uses the right segment's properties.
    void average_previous()
    {
        const size_t ns = segments(), nf = faces(), nc = config_.n_components;
        const auto& p = previous_.properties;
        previous_faces_.assign(fields() * nf, 0);
        for (size_t i = 0; i < nf; ++i) {
            for (size_t phase = 0; phase < 2; ++phase) {
                const size_t rho = 2 + phase, mu = 4 + phase, x = 6 + phase * nc;
                const double sl = at(p, phase, i, ns), sr = at(p, phase, i + 1, ns);
                const double wl = sl * at(p, rho, i, ns), wr = sr * at(p, rho, i + 1, ns);
                at(previous_faces_, phase, i, nf) = (sl + sr) / 2;
                const bool right = phase == 0 ? sl == 0 : wl == 0 && wr > 0;
                const bool left = phase == 0 ? sr == 0 : wr == 0 && wl > 0;
                if (right || left) {
                    const size_t side = right ? i + 1 : i;
                    at(previous_faces_, rho, i, nf) = at(p, rho, side, ns);
                    at(previous_faces_, mu, i, nf) = at(p, mu, side, ns);
                    for (size_t c = 0; c < nc; ++c)
                        at(previous_faces_, x + c, i, nf) = at(p, x + c, side, ns);
                } else if (phase == 0 || wl + wr > 0) {
                    at(previous_faces_, rho, i, nf) = (at(p, rho, i, ns) + at(p, rho, i + 1, ns)) / 2;
                    at(previous_faces_, mu, i, nf) = (at(p, mu, i, ns) + at(p, mu, i + 1, ns)) / 2;
                    for (size_t c = 0; c < nc; ++c)
                        at(previous_faces_, x + c, i, nf) = (at(p, x + c, i, ns) * wl + at(p, x + c, i + 1, ns) * wr) / (wl + wr);
                }
            }
        }
        // A PH control row can combine an artificial pressure with its neighbor's
        // enthalpy. Use physical-segment properties, but retain both pressures in
        // the momentum equation.
        if (config_.exclude_control_properties)
            for (size_t i = 0; i < nf; ++i) {
                const int ghost = config_.control_property_segment;
                if (ghost != int(i) && ghost != int(i + 1)) continue;
                const size_t other = ghost == int(i) ? i + 1 : i;
                for (size_t field = 0; field < fields(); ++field)
                    at(previous_faces_, field, i, nf) = at(p, field, other, ns);
            }
    }

    double boundary_momentum(const pipe_momentum_source& source, double time) const
    {
        const double rate = time < source.duration ? time / source.duration * source.target : source.target;
        if (source.upstream) return source.upstream_momentum * std::pow(rate / source.target, 2);
        // Prescribed outflow has no separate external momentum closure. A
        // physically consistent extension needs upstream composition in molar
        // units; phase mass fractions alone are not an overall mole fraction.
        if (!source.injection || rate == 0) return 0;
        const size_t i = source.segment, n = segments();
        const auto& p = previous_.properties;
        const double sg = at(p, 0, i, n), sl = at(p, 1, i, n), rg = at(p, 2, i, n), rl = at(p, 3, i, n);
        // rate is kmol/day and molar_mass kg/kmol; convert to kg/s. These
        // source branches assume no immobile phase and use the full pipe area.
        const double mass_rate = rate * source.molar_mass / 86400, area = config_.area;
        double vg = 0, vl = 0;
        const bool liquid = rl > 0 && sl > 1e-12;
        if (sg == 0 && liquid) vl = mass_rate / rl / area;
        else if (sg == 1 || !liquid) vg = mass_rate / rg / area;
        else if (sg > 0 && liquid) {
            const double gas_fraction = sg * rg / (sg * rg + sl * rl);
            vg = mass_rate * gas_fraction / rg / (area * sg);
            vl = mass_rate * (1 - gas_fraction) / rl / (area * sl);
        } else throw std::domain_error("Invalid pipe source phase holdup");
        return area * (rg * sg * vg * vg + rl * sl * vl * vl);
    }

    std::vector<double> accepted_interfacial_tension() const
    {
        const size_t nf = faces(), nc = config_.n_components, width = 2 + 2 * nc;
        std::vector<double> sigma(nf, config_.constant_ift);
        if (!accepted_.valid || !ift_evaluator_) return sigma;
        std::vector<size_t> selected;
        std::vector<double> points;
        selected.reserve(nf);
        points.reserve(nf * width);
        for (size_t i = 0; i < nf; ++i) {
            if (at(previous_faces_, 0, i, nf) <= 0 || at(previous_faces_, 1, i, nf) <= 0) continue;
            selected.push_back(i);
            points.push_back(at(previous_faces_, 2, i, nf));
            points.push_back(at(previous_faces_, 3, i, nf));
            for (size_t c = 0; c < 2 * nc; ++c) points.push_back(at(previous_faces_, 6 + c, i, nf));
        }
        if (selected.empty()) return sigma;
        // Evaluate the configured Python property once per attempt after native
        // face averaging. Reuse these accepted-state values throughout Newton
        // iterations and numerical perturbations; do not average segment IFTs.
        std::vector<double> values(selected.size(), 0);
        if (points.size() != selected.size() * width
            || ift_evaluator_->evaluate_batch(points, int(selected.size()), values, 1) < 0
            || values.size() != selected.size())
            throw std::runtime_error("Pipe interfacial-tension property evaluation failed");
        for (size_t j = 0; j < selected.size(); ++j) {
            if (!std::isfinite(values[j]) || values[j] < 0)
                throw std::domain_error("Pipe interfacial tension must be finite and nonnegative");
            sigma[selected[j]] = values[j];
        }
        return sigma;
    }

    void prepare_attempt(const std::vector<double>& old_states, double seconds, double time)
    {
        const size_t nf = faces();
        if (accepted_.valid) previous_ = accepted_;
        else {
            properties(old_states, previous_.properties);
            previous_.density.assign(nf, 0);
            previous_.mass_flux.assign(nf, 0);
            previous_.mixture_velocity.assign(nf, 0);
            previous_.gas_velocity.assign(nf, 0);
            previous_.liquid_velocity.assign(nf, 0);
        }
        average_previous();
        const auto surface_tension = accepted_interfacial_tension();
        // Startup has zero accepted velocity, C0=1 and zero drift. Subsequent
        // attempts freeze closures from accepted history, including retries.
        profile_.assign(nf, 1); drift_.assign(nf, 0);
        std::vector<double> interface_momentum(nf + 2, 0), segment_momentum(nf + 1, 0);
        weight_.resize(nf); left_transport_.resize(nf); right_transport_.resize(nf);
        for (size_t i = 0; i < nf; ++i) {
            const double sg = at(previous_faces_, 0, i, nf), sl = at(previous_faces_, 1, i, nf);
            const double rg = at(previous_faces_, 2, i, nf), rl = at(previous_faces_, 3, i, nf);
            const double mug = at(previous_faces_, 4, i, nf), mul = at(previous_faces_, 5, i, nf);
            if (!accepted_.valid) previous_.density[i] = mixture(sg, sl, rg, rl, 1).density;
            if (accepted_.valid && sg > 0 && sl > 0) {
                const double sigma = surface_tension[i];
                if (rg <= 0 || rl <= 0 || mul <= 0 || !std::isfinite(sigma)
                    || (config_.drift.model != drift_model::bravo && (sigma <= 0 || rl <= rg)))
                    throw std::domain_error("Pipe drift is outside its gas/liquid property domain");
                const accepted_face face{sg, sl, rg, rl, mug, mul, previous_.mixture_velocity[i],
                    previous_.gas_velocity[i], previous_.liquid_velocity[i], sigma, config_.inclinations[i]};
                const auto closure = drift_closure(face, config_.drift, config_.enable_profile, config_.enable_drift);
                profile_[i] = closure.profile; drift_[i] = closure.drift;
            }
            // Saturation-weighted mobile-phase viscosity, as in Beggs and
            // Brill, equation 1.38. It is not a harmonic or mass-weighted mean.
            const double mu = (sg * mug + sl * mul) / (sg + sl);
            const double re = previous_.density[i] * std::fabs(previous_.mixture_velocity[i]) * config_.drift.diameter / mu;
            const double friction = fanning_friction(re, config_.drift.relative_roughness, config_.wang_friction);
            weight_[i] = 1 / (1 / seconds + config_.perimeter * friction * std::fabs(previous_.mixture_velocity[i]) / (2 * config_.area));
            interface_momentum[i + 1] = config_.area * (rg * sg * std::pow(previous_.gas_velocity[i], 2)
                + rl * sl * std::pow(previous_.liquid_velocity[i], 2));
        }
        for (const auto& source : sources_)
            interface_momentum[source.segment == 0 ? 0 : nf + 1] = boundary_momentum(source, time);
        for (size_t side = 0; side < 2; ++side)
            if (has_external_momentum_[side]) interface_momentum[side == 0 ? 0 : nf + 1] = external_momentum_[side];
        // Interpolate accepted convective momentum to cell centers. An upwind
        // transport scheme is a possible stability extension (A transient
        // geothermal wellbore simulator, 2023), not the discretization used here.
        for (size_t i = 0; i < nf + 1; ++i) {
            const double dm = i == 0 && has_external_momentum_[0] ? external_distance_[0] : config_.transport_distances[i];
            const double dp = i == nf && has_external_momentum_[1] ? external_distance_[1] : config_.transport_distances[i + 1];
            segment_momentum[i] = (config_.area * interface_momentum[i] / dm + config_.area * interface_momentum[i + 1] / dp)
                / (config_.area / dm + config_.area / dp);
            if (plenum_segments_[i]) segment_momentum[i] = 0;
        }
        for (size_t i = 0; i < nf; ++i) {
            left_transport_[i] = segment_momentum[i]; right_transport_[i] = segment_momentum[i + 1];
        }
        attempt_ready_ = true;
        attempt_dt_ = seconds; attempt_time_ = time;
    }

    // Read local derivatives using explicit global block IDs. Face rows
    // contain left-segment variables then right-segment variables; avoid
    // expanding them into a dense whole-pipe Jacobian.
    void property_derivatives(const std::vector<double>& operators)
    {
        const size_t ns = segments(), nv = config_.n_vars, no = config_.n_ops;
        segment_derivatives_.assign(4 * ns * nv, 0);
        auto op = [&](size_t i, int offset, size_t phase, size_t v) {
            return operators[(size_t(config_.block_ids[i]) * no + offset + config_.phase_indices[phase]) * nv + v];
        };
        for (size_t i = 0; i < ns; ++i) for (size_t v = 0; v < nv; ++v) {
            segment_derivatives_[(0 * ns + i) * nv + v] = op(i, config_.saturation_operator, 0, v);
            segment_derivatives_[(2 * ns + i) * nv + v] = op(i, config_.density_operator, 0, v);
            double ds = 0, dmass = 0, mass = 0;
            for (size_t phase = 1; phase < config_.phase_indices.size(); ++phase) {
                const double s = raw(i, phase, 0), rho = raw(i, phase, 1);
                const double derivative_s = op(i, config_.saturation_operator, phase, v);
                ds += derivative_s;
                dmass += s * op(i, config_.density_operator, phase, v) + rho * derivative_s;
                mass += s * rho;
            }
            segment_derivatives_[(1 * ns + i) * nv + v] = ds;
            const double sl = at(candidate_.properties, 1, i, ns);
            segment_derivatives_[(3 * ns + i) * nv + v] = config_.phase_indices.size() == 2
                ? op(i, config_.density_operator, 1, v) : (sl > 0 ? (sl * dmass - mass * ds) / (sl * sl) : 0);
        }
    }

    void current(const std::vector<double>& states, bool differentiate, const std::vector<double>& operators)
    {
        candidate_.valid = false;
        const size_t ns = segments(), nf = faces(), nv = config_.n_vars, nd = 2 * nv;
        properties(states, candidate_.properties);
        if (differentiate) property_derivatives(operators);
        current_faces_.assign(4 * nf, 0);
        candidate_.density.resize(nf); candidate_.mass_flux.resize(nf); candidate_.mixture_velocity.resize(nf);
        candidate_.gas_velocity.resize(nf); candidate_.liquid_velocity.resize(nf);
        velocities_.assign(config_.n_phases * nf, 0);
        velocity_derivatives_.assign(config_.n_phases * nf * nd, 0);
        equipment_power_.assign(nf, 0);
        equipment_pressure_.assign(nf, 0);
        equipment_power_derivatives_.assign(nf * nd, 0);
        for (size_t i = 0; i < nf; ++i) {
            int density_side[2] = {-1, -1};
            for (size_t p = 0; p < 2; ++p) {
                const double sl = at(candidate_.properties, p, i, ns), sr = at(candidate_.properties, p, i + 1, ns);
                at(current_faces_, p, i, nf) = (sl + sr) / 2;
                density_side[p] = sl == 0 ? 1 : (sr == 0 ? 0 : -1);
                at(current_faces_, 2 + p, i, nf) = density_side[p] < 0
                    ? (at(candidate_.properties, 2 + p, i, ns) + at(candidate_.properties, 2 + p, i + 1, ns)) / 2
                    : at(candidate_.properties, 2 + p, i + density_side[p], ns);
            }
            const bool exclude = config_.exclude_control_properties
                && (config_.control_property_segment == int(i) || config_.control_property_segment == int(i + 1));
            const size_t property_side = config_.control_property_segment == int(i) ? 1 : 0;
            if (exclude) {
                for (size_t field = 0; field < 4; ++field)
                    at(current_faces_, field, i, nf) = at(candidate_.properties, field, i + property_side, ns);
                density_side[0] = density_side[1] = int(property_side);
            }
            const double sg = at(current_faces_, 0, i, nf), sl = at(current_faces_, 1, i, nf);
            const double rg = at(current_faces_, 2, i, nf), rl = at(current_faces_, 3, i, nf);
            const auto rho = mixture(sg, sl, rg, rl, profile_[i]);
            const double gravity = config_.drift.gravity * std::cos(config_.inclinations[i]);
            double flux = mixture_mass_flux(states[i * nv + config_.pressure_variable] * 1e5,
                states[(i + 1) * nv + config_.pressure_variable] * 1e5, config_.distances[i], gravity,
                rho.density, weight_[i], previous_.density[i], previous_.mixture_velocity[i],
                left_transport_[i], right_transport_[i], config_.area, attempt_dt_);
            pump_connection_result machine{};
            const bool has_pump = pump_indices_[i] >= 0;
            if (has_pump) {
                for (size_t side = 0; side < 2; ++side)
                    if (at(candidate_.properties, 0, i + side, ns) != 0
                        || std::fabs(at(candidate_.properties, 1, i + side, ns) - 1) > 1e-12)
                        throw std::domain_error("Incompressible pump coupling requires single-phase liquid at both endpoints");
                const auto& pump = pumps_[pump_indices_[i]];
                machine = solve_pump_connection(pump.pump, flux, rho.density,
                    at(candidate_.properties, 3, i, ns), config_.area, weight_[i] / config_.distances[i], pump.speed);
                flux = machine.mass_flux;
                equipment_power_[i] = machine.fluid_power;
                equipment_pressure_[i] = machine.pressure_rise;
            }
            if (compressor_indices_[i] >= 0) {
                for (size_t side = 0; side < 2; ++side)
                    if (at(candidate_.properties, 1, i + side, ns) != 0
                        || std::fabs(at(candidate_.properties, 0, i + side, ns) - 1) > 1e-12)
                        throw std::domain_error("Compressor coupling requires single-phase gas at both endpoints");
                auto& compressor = compressors_[compressor_indices_[i]];
                const auto value = compressor.compressor.solve(flux, rho.density,
                    states[i * nv + config_.pressure_variable] * 1e5, config_.area, weight_[i] / config_.distances[i]);
                std::vector<double> input(states.begin() + i * nv, states.begin() + (i + 1) * nv);
                input.push_back(value.pressure_rise == 0 ? states[i * nv + config_.pressure_variable]
                                                        : value.discharge_pressure / 1e5);
                if (input != compressor.cached_input) {
                    std::vector<double> raw(3 + config_.n_components, 0);
                    if (compressor.thermodynamics->evaluate(input, raw) < 0 || raw.size() != size_t(3 + config_.n_components))
                        throw std::runtime_error("Compressor thermodynamic property evaluation failed");
                    for (double entry : raw)
                        if (!std::isfinite(entry)) throw std::domain_error("Nonfinite compressor thermodynamic property");
                    if (std::fabs(raw[2] - 1) > 1e-12)
                        throw std::domain_error("Compressor isentropic discharge must be single-phase gas");
                    compressor.cached_input = input;
                    compressor.cached_values = std::move(raw);
                }
                const auto& raw = compressor.cached_values;
                double mw = 0, mole_sum = 0;
                for (size_t component = 0; component < size_t(config_.n_components); ++component) {
                    if (raw[3 + component] < 0) throw std::domain_error("Invalid compressor composition");
                    mw += raw[3 + component] * compressor.molecular_weights[component];
                    mole_sum += raw[3 + component];
                }
                if (mw <= 0 || std::fabs(mole_sum - 1) > 1e-10)
                    throw std::domain_error("Compressor mole fractions must sum to one");
                const auto work = isentropic_compressor_work(at(candidate_.properties, 2, i, ns) * value.volume_rate,
                    raw[0] * 1000 / mw, raw[1] * 1000 / mw, value.efficiency);
                flux = value.mass_flux;
                equipment_power_[i] = work.fluid_power;
                equipment_pressure_[i] = value.pressure_rise;
            }
            const phase_face face{sg, sl, rg, rl, profile_[i], flux, rho.adjusted_density, drift_[i]};
            auto value = velocity(face);
            const bool stop_g = (value.gas > 0 && at(candidate_.properties, 0, i, ns) == 0)
                || (value.gas < 0 && at(candidate_.properties, 0, i + 1, ns) == 0);
            const bool stop_l = (value.liquid > 0 && at(candidate_.properties, 1, i, ns) == 0)
                || (value.liquid < 0 && at(candidate_.properties, 1, i + 1, ns) == 0);
            if (stop_g) value.gas = 0;
            if (stop_l) value.liquid = 0;
            candidate_.density[i] = rho.density; candidate_.mass_flux[i] = flux;
            candidate_.mixture_velocity[i] = flux / rho.density;
            candidate_.gas_velocity[i] = value.gas; candidate_.liquid_velocity[i] = value.liquid;
            velocities_[config_.phase_indices[0] * nf + i] = value.gas * 86400;
            for (size_t phase = 1; phase < config_.phase_indices.size(); ++phase)
                velocities_[config_.phase_indices[phase] * nf + i] = value.liquid * 86400;
            if (!differentiate || compressor_indices_[i] >= 0) continue;
            for (size_t j = 0; j < nd; ++j) {
                const size_t side = j / nv, v = j % nv, segment = i + side;
                double d[4];
                for (size_t field = 0; field < 4; ++field) {
                    const double factor = field < 2 ? (exclude ? double(side == property_side) : 0.5)
                        : (density_side[field - 2] < 0 ? 0.5 : double(int(side) == density_side[field - 2]));
                    d[field] = factor * segment_derivatives_[(field * ns + segment) * nv + v];
                }
                const auto drho = mixture_derivative(sg, sl, rg, rl, profile_[i], d[0], d[1], d[2], d[3]);
                const size_t block = config_.block_ids[segment];
                const double dp = operators[(block * config_.n_ops + config_.pressure_operator) * nv + v] * 1e5;
                double dflux = mixture_mass_flux_derivative(side == 0 ? dp : 0, side == 1 ? dp : 0,
                    drho.density, config_.distances[i], gravity, weight_[i]);
                if (has_pump) {
                    const double inlet_derivative = side == 0 ? segment_derivatives_[(3 * ns + i) * nv + v] : 0;
                    equipment_power_derivatives_[i * nd + j] = machine.power_derivatives[0] * dflux
                        + machine.power_derivatives[1] * drho.density + machine.power_derivatives[2] * inlet_derivative;
                    dflux = machine.flux_derivatives[0] * dflux + machine.flux_derivatives[1] * drho.density
                        + machine.flux_derivatives[2] * inlet_derivative;
                }
                const phase_face_derivative derivative{d[0], d[1], d[2], d[3], dflux, drho.adjusted_density};
                auto dv = velocity_derivative(face, derivative);
                if (stop_g) dv.gas = 0;
                if (stop_l) dv.liquid = 0;
                velocity_derivatives_[(config_.phase_indices[0] * nf + i) * nd + j] = dv.gas * 86400;
                for (size_t phase = 1; phase < config_.phase_indices.size(); ++phase)
                    velocity_derivatives_[(config_.phase_indices[phase] * nf + i) * nd + j] = dv.liquid * 86400;
            }
        }
        candidate_.valid = true;
    }

public:
    pipe_runtime(pipe_runtime_config config, operator_set_evaluator_iface* evaluator)
        : config_(std::move(config)), property_evaluator_(evaluator)
    {
        if (!evaluator || segments() < 2 || config_.n_vars <= 0 || config_.n_components <= 0 || config_.n_phases < 2
            || config_.phase_indices.size() < 2 || config_.phase_indices.size() > 3 || config_.property_stride <= 0
            || config_.property_indices.size() != config_.phase_indices.size() * raw_phase_stride()
            || config_.distances.size() != faces() || config_.transport_distances.size() != faces() + 2
            || config_.inclinations.size() != faces() || config_.area <= 0 || config_.perimeter <= 0)
            throw std::invalid_argument("Invalid native pipe configuration");
        pump_indices_.assign(faces(), -1);
        compressor_indices_.assign(faces(), -1);
        plenum_segments_.assign(segments(), false);
        for (int phase : config_.phase_indices)
            if (phase < 0 || phase >= config_.n_phases) throw std::invalid_argument("Invalid native pipe phase index");
        for (int slot : config_.property_indices)
            if (slot < 0 || slot >= config_.property_stride) throw std::invalid_argument("Invalid native pipe property index");
        for (int block : config_.block_ids)
            if (block < 0) throw std::invalid_argument("Invalid native pipe block index");
        for (double dx : config_.distances)
            if (!std::isfinite(dx) || dx <= 0) throw std::invalid_argument("Pipe distances must be positive and finite");
        for (double dx : config_.transport_distances)
            if (!std::isfinite(dx) || dx <= 0) throw std::invalid_argument("Pipe transport distances must be positive and finite");
        if (config_.numerical_derivatives && config_.perturbations.size() != size_t(config_.n_vars))
            throw std::invalid_argument("Native pipe perturbations must match the variable count");
        for (double epsilon : config_.perturbations)
            if (!std::isfinite(epsilon) || epsilon <= 0) throw std::invalid_argument("Pipe perturbations must be positive and finite");
        if (config_.pressure_variable < 0 || config_.pressure_variable >= config_.n_vars)
            throw std::invalid_argument("Invalid native pipe pressure variable");
        if (config_.exclude_control_properties && (config_.control_property_segment < 0
            || size_t(config_.control_property_segment) >= segments()))
            throw std::invalid_argument("Invalid pipe control-property segment");
        const int largest_phase = *std::max_element(config_.phase_indices.begin(), config_.phase_indices.end());
        if (config_.n_ops > 0 && (config_.pressure_operator < 0 || config_.pressure_operator >= config_.n_ops
            || config_.density_operator < 0 || config_.density_operator + largest_phase >= config_.n_ops
            || config_.saturation_operator < 0 || config_.saturation_operator + largest_phase >= config_.n_ops))
            throw std::invalid_argument("Invalid native pipe operator layout");
    }

    void set_interfacial_tension(operator_set_evaluator_iface* evaluator)
    {
        if (!evaluator || attempt_ready_ || accepted_steps_)
            throw std::invalid_argument("Configure the IFT property before evaluating the pipe");
        ift_evaluator_ = evaluator;
    }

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
    const std::vector<pipe_pump_connection>& pumps() const { return pumps_; }
    const std::vector<pipe_compressor_connection>& compressors() const { return compressors_; }
    std::vector<size_t> equipment_edges() const
    {
        std::vector<size_t> edges;
        for (const auto& pump : pumps_) edges.push_back(pump.edge);
        for (const auto& compressor : compressors_) edges.push_back(compressor.edge);
        return edges;
    }
    size_t accepted_steps() const { return accepted_steps_; }

    double accepted_momentum(size_t edge) const
    {
        if (edge >= faces()) throw std::out_of_range("Network momentum edge is outside the pipe");
        return accepted_momentum_.empty() ? 0 : accepted_momentum_[edge];
    }

    const std::vector<double>& left_transport() const { return left_transport_; }
    const std::vector<double>& right_transport() const { return right_transport_; }

    void set_plenum_segment(int segment)
    {
        if (segment < 0 || size_t(segment) >= segments() || attempt_ready_ || accepted_steps_)
            throw std::invalid_argument("Configure plenum boundaries before pipe evaluation");
        plenum_segments_[segment] = true;
    }

    void set_external_momentum(int side, double momentum, double distance)
    {
        if (side < 0 || side > 1 || !std::isfinite(momentum) || momentum < 0
            || !std::isfinite(distance) || distance <= 0)
            throw std::invalid_argument("Invalid network momentum boundary");
        external_momentum_[side] = momentum; external_distance_[side] = distance;
        has_external_momentum_[side] = true;
    }

    void clear_sources() { sources_.clear(); injections_.clear(); }

    bool has_prescribed_injection(size_t segment) const
    {
        return std::any_of(injections_.begin(), injections_.end(),
            [segment](const pipe_prescribed_injection& source) { return size_t(source.segment) == segment; });
    }

    void add_prescribed_injection(int segment, double target, double duration,
                                  std::vector<double> composition, double molar_mass, double enthalpy)
    {
        if (segment < 0 || size_t(segment) >= segments() || !std::isfinite(target) || target <= 0
            || !std::isfinite(duration) || duration < 0 || !std::isfinite(molar_mass) || molar_mass <= 0
            || !std::isfinite(enthalpy) || composition.size() != size_t(config_.n_components)
            || config_.n_vars != config_.n_components + int(config_.thermal))
            throw std::invalid_argument("Invalid prescribed pipe injection");
        double sum = 0;
        for (double z : composition) {
            if (!std::isfinite(z) || z < 0) throw std::invalid_argument("Invalid injection composition");
            sum += z;
        }
        if (std::fabs(sum - 1) > 1e-12) throw std::invalid_argument("Injection composition must sum to one");
        injections_.push_back({segment, target, duration, molar_mass, enthalpy, std::move(composition)});
    }

    std::vector<double> prescribed_injection_residual(double time, const std::vector<double>& potential) const
    {
        if (!std::isfinite(time) || time < 0 || potential.size() != segments())
            throw std::invalid_argument("Invalid injection time or potential layout");
        std::vector<double> result(segments() * config_.n_vars, 0);
        for (const auto& source : injections_) {
            const size_t offset = size_t(source.segment) * config_.n_vars;
            const double rate = time < source.duration ? time / source.duration * source.target : source.target;
            for (size_t c = 0; c < source.composition.size(); ++c)
                result[offset + c] -= rate * source.composition[c];
            if (config_.thermal) {
                if (!std::isfinite(potential[source.segment])) throw std::invalid_argument("Invalid injection potential");
                result[offset + config_.n_components] -= rate * (source.enthalpy + potential[source.segment] * source.molar_mass);
            }
        }
        return result;
    }

    void add_pump(int edge, incompressible_liquid_pump pump, double speed)
    {
        if (!config_.thermal || config_.n_vars < 2 || edge < 0 || size_t(edge) >= faces() || pump_indices_[edge] >= 0
            || compressor_indices_[edge] >= 0
            || !std::isfinite(speed) || speed <= 0 || !pump.nonincreasing_head())
            throw std::invalid_argument("Invalid or duplicate pump connection, speed or head curve");
        if (accepted_steps_ || attempt_ready_)
            throw std::logic_error("Configure pump connections before evaluating the pipe");
        pump_indices_[edge] = int(pumps_.size());
        pumps_.push_back({size_t(edge), std::move(pump), speed});
    }

    void add_compressor(int edge, fixed_speed_gas_compressor compressor,
                        operator_set_evaluator_iface* thermodynamics, std::vector<double> molecular_weights)
    {
        if (!config_.thermal || config_.n_vars < 2 || edge < 0 || size_t(edge) >= faces()
            || pump_indices_[edge] >= 0 || compressor_indices_[edge] >= 0 || !thermodynamics
            || molecular_weights.size() != size_t(config_.n_components)
            || config_.perturbations.size() != size_t(config_.n_vars))
            throw std::invalid_argument("Invalid or duplicate compressor connection or thermodynamic backend");
        for (double mw : molecular_weights)
            if (!std::isfinite(mw) || mw <= 0) throw std::invalid_argument("Compressor molecular weights must be positive");
        if (accepted_steps_ || attempt_ready_)
            throw std::logic_error("Configure compressor connections before evaluating the pipe");
        compressor_indices_[edge] = int(compressors_.size());
        compressors_.push_back({size_t(edge), std::move(compressor), thermodynamics, std::move(molecular_weights), {}, {}});
    }

    void add_source(int segment, double target, double duration, double molar_mass,
                    bool upstream, double upstream_momentum, bool injection)
    {
        if ((segment != 0 && size_t(segment) != segments() - 1) || target == 0 || duration < 0
            || !std::isfinite(target) || !std::isfinite(duration) || !std::isfinite(molar_mass)
            || !std::isfinite(upstream_momentum)) throw std::invalid_argument("Invalid native pipe momentum source");
        sources_.push_back({segment, target, duration, molar_mass, upstream_momentum, upstream, injection});
    }

    void reset()
    {
        accepted_ = {}; candidate_ = {}; previous_ = {};
        attempt_ready_ = false; accepted_steps_ = 0;
        velocities_.clear(); velocity_derivatives_.clear();
        equipment_power_.clear(); equipment_power_derivatives_.clear(); equipment_pressure_.clear();
        accepted_momentum_.clear();
        for (auto& compressor : compressors_) { compressor.cached_input.clear(); compressor.cached_values.clear(); }
    }

    void accept()
    {
        if (!candidate_.valid) throw std::logic_error("Cannot accept pipe state before successful evaluation");
        accepted_momentum_.resize(faces());
        for (size_t edge = 0; edge < faces(); ++edge)
            accepted_momentum_[edge] = config_.area * (
                at(current_faces_, 2, edge, faces()) * at(current_faces_, 0, edge, faces()) * std::pow(candidate_.gas_velocity[edge], 2)
                + at(current_faces_, 3, edge, faces()) * at(current_faces_, 1, edge, faces()) * std::pow(candidate_.liquid_velocity[edge], 2));
        accepted_ = candidate_; ++accepted_steps_;
        candidate_.valid = false;
    }

    void evaluate(const std::vector<double>& old_states, const std::vector<double>& states,
                  double dt_days, double time_days, int iteration, bool update_attempt,
                  bool derivatives, const std::vector<double>& operators)
    {
        if (!std::isfinite(dt_days) || dt_days <= 0 || !std::isfinite(time_days) || time_days < 0 || iteration < 0)
            throw std::invalid_argument("Invalid native pipe timestep");
        const double seconds = dt_days * 86400;
        candidate_.valid = false;
        if (iteration == 0 && update_attempt) prepare_attempt(old_states, seconds, time_days);
        if (!attempt_ready_ || seconds != attempt_dt_ || time_days != attempt_time_)
            throw std::logic_error("Pipe attempt must be prepared before evaluation or differentiation");
        const bool numerical = config_.numerical_derivatives;
        if (derivatives && !numerical) {
            const int last = *std::max_element(config_.block_ids.begin(), config_.block_ids.end());
            if (config_.n_ops <= 0 || operators.size() < size_t(last + 1) * config_.n_ops * config_.n_vars)
                throw std::invalid_argument("Native pipe operator derivatives have an inconsistent size");
        }
        current(states, derivatives && !numerical, operators);
        if (derivatives && (numerical || !compressors_.empty())) {
            const auto base = velocities_;
            const auto base_power = equipment_power_;
            auto perturb = states;
            auto result = velocity_derivatives_;
            auto power_result = equipment_power_derivatives_;
            const size_t nv = config_.n_vars, nf = faces(), nd = 2 * nv;
            for (size_t i = 0; i < segments(); ++i) for (size_t v = 0; v < nv; ++v) {
                if (!numerical && (i == 0 || compressor_indices_[i - 1] < 0)
                    && (i == nf || compressor_indices_[i] < 0)) continue;
                const double epsilon = config_.perturbations[v];
                if (!std::isfinite(epsilon) || epsilon <= 0) throw std::invalid_argument("Pipe perturbations must be positive and finite");
                perturb[i * nv + v] = states[i * nv + v] + epsilon;
                current(perturb, false, operators);
                for (size_t edge = i == 0 ? 0 : i - 1; edge < std::min(i + 1, nf); ++edge) {
                    if (!numerical && compressor_indices_[edge] < 0) continue;
                    const size_t j = (i == edge ? 0 : nv) + v;
                    power_result[edge * nd + j] = (equipment_power_[edge] - base_power[edge]) / epsilon;
                }
                for (size_t phase = 0; phase < size_t(config_.n_phases); ++phase)
                    for (size_t edge = i == 0 ? 0 : i - 1; edge < std::min(i + 1, nf); ++edge) {
                        if (!numerical && compressor_indices_[edge] < 0) continue;
                        const size_t j = (i == edge ? 0 : nv) + v;
                        result[(phase * nf + edge) * nd + j] = (velocities_[phase * nf + edge] - base[phase * nf + edge]) / epsilon;
                    }
                perturb[i * nv + v] = states[i * nv + v];
            }
            current(states, false, operators);
            velocity_derivatives_ = std::move(result);
            equipment_power_derivatives_ = std::move(power_result);
        }
    }
};

} // namespace darts_pipe
