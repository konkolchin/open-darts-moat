#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include "evaluator_iface.h"

namespace darts_pipe {

// Raw phase fields are saturation, molar density, mole fraction and molar enthalpy.
class pipe_ipr_thermodynamics : public operator_set_evaluator_iface {
    operator_set_evaluator_iface* phase_properties_;
    size_t phases_;
    bool thermal_;

public:
    pipe_ipr_thermodynamics(operator_set_evaluator_iface* phase_properties, int phases, bool thermal);

    int evaluate(const std::vector<double>& state, std::vector<double>& values) override;
};

struct pipe_ipr_connection {
    int well_block = -1, reservoir_block = -1, rate_type = 0;
    double pi = 0.0, offset = 0.0, intercept = 0.0;
};

class pipe_linear_ipr {
    size_t nc_, nv_;
    bool thermal_, enthalpy_state_;
    double eps_z_;
    std::vector<double> mw_, steps_;
    operator_set_evaluator_iface* properties_;

public:
    pipe_linear_ipr(int nc, int nv, bool thermal, bool enthalpy_state, double eps_z,
                    std::vector<double> mw, std::vector<double> steps,
                    operator_set_evaluator_iface* properties);

    size_t n_vars() const { return nv_; }

    std::vector<double> flux(const pipe_ipr_connection& c, const std::vector<double>& well,
                             const std::vector<double>& reservoir, double well_potential,
                             double reservoir_potential) const;

    std::vector<double> derivatives(const pipe_ipr_connection& c, const std::vector<double>& well,
                                    const std::vector<double>& reservoir, double well_potential,
                                    double reservoir_potential) const;

    std::vector<double> differentiate(const pipe_ipr_connection& c, const std::vector<double>& well,
                                      const std::vector<double>& reservoir, double well_potential,
                                      double reservoir_potential, const std::vector<double>& base) const;
};
} // namespace darts_pipe
