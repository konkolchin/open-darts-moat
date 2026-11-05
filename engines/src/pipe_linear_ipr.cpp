#include "pipe_linear_ipr.h"

namespace darts_pipe {

pipe_ipr_thermodynamics::pipe_ipr_thermodynamics(operator_set_evaluator_iface* phase_properties, int phases, bool thermal)
    : phase_properties_(phase_properties), phases_(phases), thermal_(thermal)
{
    if (!phase_properties || phases < 1) throw std::invalid_argument("Invalid IPR phase backend");
}

int pipe_ipr_thermodynamics::evaluate(const std::vector<double>& state, std::vector<double>& values)
{
    std::vector<double> raw(4 * phases_, 0);
    if (phase_properties_->evaluate(state, raw) < 0 || raw.size() != 4 * phases_)
        throw std::runtime_error("IPR phase property evaluation failed");
    double density = 0, enthalpy = 0;
    for (size_t j = 0; j < phases_; ++j) {
        const double s = raw[4*j], rho = raw[4*j+1], nu = raw[4*j+2], h = raw[4*j+3];
        if (!std::isfinite(s) || !std::isfinite(rho) || !std::isfinite(nu) || !std::isfinite(h)
            || s < 0 || rho < 0 || nu < 0 || (s > 0 && rho <= 0))
            throw std::domain_error("Invalid IPR phase properties");
        density += s * rho;
        if (thermal_) enthalpy += nu * h;
    }
    if (!std::isfinite(density) || density <= 0 || !std::isfinite(enthalpy))
        throw std::domain_error("Invalid IPR mixture properties");
    values = {density, enthalpy};
    return 0;
}

pipe_linear_ipr::pipe_linear_ipr(int nc, int nv, bool thermal, bool enthalpy_state, double eps_z,
                std::vector<double> mw, std::vector<double> steps,
                operator_set_evaluator_iface* properties)
    : nc_(nc), nv_(nv), thermal_(thermal), enthalpy_state_(enthalpy_state),
      eps_z_(eps_z), mw_(std::move(mw)), steps_(std::move(steps)), properties_(properties)
{
    if (nc < 1 || nv != nc + int(thermal) || mw_.size() != nc_ || steps_.size() != nv_
        || !std::isfinite(eps_z) || eps_z <= 0 || eps_z * nc >= 1 || !properties)
        throw std::invalid_argument("Invalid linear IPR configuration");
    for (double value : mw_) if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("Invalid IPR molecular weights");
    for (double value : steps_) if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("Invalid IPR differentiation steps");
}

std::vector<double> pipe_linear_ipr::flux(const pipe_ipr_connection& c, const std::vector<double>& well,
                         const std::vector<double>& reservoir, double well_potential,
                         double reservoir_potential) const
{
    if (well.size() != nv_ || reservoir.size() != nv_ || c.rate_type < 0 || c.rate_type > 2
        || !std::isfinite(c.pi) || !std::isfinite(c.offset) || !std::isfinite(c.intercept)
        || !std::isfinite(well_potential) || !std::isfinite(reservoir_potential))
        throw std::invalid_argument("Invalid linear IPR connection or states");
    for (const auto* state : {&well, &reservoir}) for (double value : *state)
        if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite IPR state");
    const double rate = c.intercept + c.pi * (well[0] - reservoir[0] - c.offset);
    const auto& upstream = rate >= 0 ? well : reservoir;
    std::vector<double> z(nc_, 1);
    if (nc_ > 1) {
        std::copy_n(upstream.begin() + 1, nc_ - 1, z.begin());
        z.back() = 1 - std::accumulate(z.begin(), z.end() - 1, 0.0);
        for (double& value : z) value = std::max(value, eps_z_);
        const double sum = std::accumulate(z.begin(), z.end(), 0.0);
        for (double& value : z) value /= sum;
    }
    const double mw = std::inner_product(z.begin(), z.end(), mw_.begin(), 0.0);
    double molar_rate = c.rate_type == 1 ? rate / mw : rate;
    double enthalpy = thermal_ && enthalpy_state_ ? upstream.back() : 0;
    if (c.rate_type == 2 || (thermal_ && !enthalpy_state_)) {
        std::vector<double> properties(2, 0);
        if (properties_->evaluate(upstream, properties) < 0 || properties.size() != 2
            || !std::isfinite(properties[0]) || !std::isfinite(properties[1]) || properties[0] <= 0)
            throw std::runtime_error("IPR thermodynamic property evaluation failed");
        if (c.rate_type == 2) molar_rate *= properties[0];
        if (thermal_ && !enthalpy_state_) enthalpy = properties[1];
    }
    std::vector<double> result(2 * nv_, 0);
    for (size_t i = 0; i < nc_; ++i) result[i] = molar_rate * z[i];
    if (thermal_) result[nc_] = molar_rate * (enthalpy + mw * (rate >= 0 ? well_potential : reservoir_potential));
    for (size_t i = 0; i < nv_; ++i) {
        if (!std::isfinite(result[i])) throw std::domain_error("Nonfinite linear IPR flux");
        result[nv_ + i] = -result[i];
    }
    return result;
}

std::vector<double> pipe_linear_ipr::derivatives(const pipe_ipr_connection& c, const std::vector<double>& well,
                                const std::vector<double>& reservoir, double well_potential,
                                double reservoir_potential) const
{
    const auto base = flux(c, well, reservoir, well_potential, reservoir_potential);
    return differentiate(c, well, reservoir, well_potential, reservoir_potential, base);
}

std::vector<double> pipe_linear_ipr::differentiate(const pipe_ipr_connection& c, const std::vector<double>& well,
                                  const std::vector<double>& reservoir, double well_potential,
                                  double reservoir_potential, const std::vector<double>& base) const
{
    const size_t n = 2 * nv_;
    std::vector<double> result(n * n, 0);
    for (size_t side = 0; side < 2; ++side) for (size_t v = 0; v < nv_; ++v) {
        auto state = side == 0 ? well : reservoir;
        double delta = std::max(std::fabs(state[v]) * 1e-7, steps_[v]);
        if (v > 0 && v < nc_) {
            const double others = std::accumulate(state.begin() + 1, state.begin() + nc_, 0.0) - state[v];
            const double up = std::max(0.0, 1 - eps_z_ - others - state[v]);
            const double down = std::max(0.0, state[v] - eps_z_);
            delta = up > 0 ? std::min(delta, up) : -std::min(delta, down);
        }
        if (delta == 0) continue;
        state[v] += delta;
        const auto perturbed = flux(c, side == 0 ? state : well, side == 1 ? state : reservoir,
                                    well_potential, reservoir_potential);
        for (size_t row = 0; row < n; ++row)
            result[row * n + side * nv_ + v] = (perturbed[row] - base[row]) / delta;
    }
    return result;
}

} // namespace darts_pipe
