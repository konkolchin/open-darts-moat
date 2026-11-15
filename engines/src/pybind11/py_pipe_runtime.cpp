#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <map>
#include <set>
#include <array>
#include "engine_base.h"
#include "ms_well.h"
#include "pipe_runtime.h"
#include "pipe_linear_ipr.h"

namespace py = pybind11;
using namespace darts_pipe;

namespace {
py::array_t<double> copy_array(const std::vector<double>& source)
{
    py::array_t<double> result({py::ssize_t(source.size())}, {py::ssize_t(sizeof(double))});
    std::copy(source.begin(), source.end(), result.mutable_data());
    return result;
}

std::vector<double> connection_signs(const pipe_runtime& pipe, const engine_base& engine)
{
    const auto& c = pipe.config();
    const size_t nf = c.block_ids.size() - 1;
    if (c.connection_ids.size() != nf || !engine.mesh || engine.n_vars != c.n_vars)
        throw std::invalid_argument("Native pipe and engine connection layouts do not agree");
    const auto* mesh = engine.mesh;
    std::vector<double> signs(nf);
    for (size_t i = 0; i < nf; ++i) {
        const int index = c.connection_ids[i], left = c.block_ids[i], right = c.block_ids[i + 1];
        if (index < 0 || size_t(index) >= mesh->one_way_to_conn_index_forward.size())
            throw std::invalid_argument("Native pipe connection is outside the mesh");
        const auto forward = mesh->one_way_to_conn_index_forward[index];
        if (!mesh->is_dfm_conn[forward]) throw std::invalid_argument("Native pipe connection is not a DFM edge");
        const int m = mesh->block_m[forward], p = mesh->block_p[forward];
        if (m == left && p == right) signs[i] = 1;
        else if (m == right && p == left) signs[i] = -1;
        else throw std::invalid_argument("Native pipe endpoints do not match the mesh edge");
    }
    return signs;
}

void publish(const pipe_runtime& pipe, engine_base& engine, ms_well& well)
{
    const auto& c = pipe.config();
    const size_t nf = c.block_ids.size() - 1, nv = c.n_vars, nd = 2 * nv;
    if (well.ms_type != ms_well::MS_Type::DFM || size_t(well.num_segments) != nf + 1)
        throw std::invalid_argument("Native pipe and engine connection layouts do not agree");
    if (pipe.phase_velocities().size() != size_t(c.n_phases) * nf
        || pipe.phase_velocity_derivatives().size() != size_t(c.n_phases) * nf * nd)
        throw std::logic_error("Pipe publication requires a successful velocity and derivative evaluation");
    const auto signs = connection_signs(pipe, engine);
    const auto head = std::find(c.connection_ids.begin(), c.connection_ids.end(), well.well_head_conn_idx);
    if (head == c.connection_ids.end())
        throw std::invalid_argument("The well adapter requires its existing control connection in the pipe layout");
    std::vector<size_t> order{size_t(head - c.connection_ids.begin())};
    for (size_t i = 0; i < nf; ++i) if (i != order.front()) order.push_back(i);
    well.dfm_connection_indices.resize(nf);
    for (size_t output = 0; output < nf; ++output) well.dfm_connection_indices[output] = c.connection_ids[order[output]];
    well.phases_vels.resize(c.n_phases * nf);
    well.phases_vels_ders.resize(c.n_phases * nf * nd);
    const auto& velocity = pipe.phase_velocities();
    const auto& derivative = pipe.phase_velocity_derivatives();
    for (size_t phase = 0; phase < size_t(c.n_phases); ++phase) for (size_t output = 0; output < nf; ++output) {
        const size_t i = order[output];
        well.phases_vels[phase * nf + output] = signs[i] * velocity[phase * nf + i];
        for (size_t j = 0; j < nd; ++j) {
            const size_t column = c.block_ids[i] < c.block_ids[i + 1] ? j : (j < nv ? j + nv : j - nv);
            well.phases_vels_ders[(phase * nf + output) * nd + j] = signs[i] * derivative[(phase * nf + i) * nd + column];
        }
    }
}

void evaluate_states(pipe_runtime& pipe, engine_base& engine, double dt, double time, int iteration)
{
    const auto& c = pipe.config();
    if (engine.n_vars != c.n_vars || engine.n_ops != c.n_ops)
        throw std::invalid_argument("Native pipe and engine operator layouts do not agree");
    std::vector<double> states(c.block_ids.size() * c.n_vars), old(states.size());
    std::vector<double> pressure_corrections(c.block_ids.size());
    for (size_t i = 0; i < c.block_ids.size(); ++i) {
        const size_t block = c.block_ids[i];
        if ((block + 1) * c.n_vars > engine.X.size() || (block + 1) * c.n_vars > engine.Xn.size())
            throw std::out_of_range("Native pipe block is outside the engine state");
        std::copy_n(engine.X.begin() + block * c.n_vars, c.n_vars, states.begin() + i * c.n_vars);
        std::copy_n(engine.Xn.begin() + block * c.n_vars, c.n_vars, old.begin() + i * c.n_vars);
        pressure_corrections[i] = engine.dfm_pressure_correction(index_t(block * c.n_vars + c.pressure_variable));
    }
    pipe.evaluate(old, states, dt, time, iteration, true, true, engine.op_ders_arr, pressure_corrections);
}

void configure_well_boundary(pipe_runtime& pipe, ms_well& well)
{
    int segment = -1;
    if (well.control.get_well_control_type() != well_control_iface::NONE) {
        const auto& blocks = pipe.config().block_ids;
        const auto head = std::find(blocks.begin(), blocks.end(), well.well_head_idx);
        if (head == blocks.end()) throw std::invalid_argument("Controlled wellhead is outside the pipe layout");
        segment = int(head - blocks.begin());
    }
    pipe.set_outflow_boundary(segment);
}

void evaluate_engine(pipe_runtime& pipe, engine_base& engine, ms_well& well,
                     double dt, double time, int iteration)
{
    configure_well_boundary(pipe, well);
    evaluate_states(pipe, engine, dt, time, iteration);
    publish(pipe, engine, well);
}

void publish_network(const std::vector<pipe_runtime*>& pipes, engine_base& engine, const std::vector<ms_well*>& owners)
{
    if (pipes.size() != owners.size()) throw std::invalid_argument("Network pipe and owner counts differ");
    std::map<ms_well*, std::vector<pipe_runtime*>> groups;
    for (size_t i = 0; i < pipes.size(); ++i) {
        if (!pipes[i] || !owners[i] || owners[i]->ms_type != ms_well::MS_Type::DFM)
            throw std::invalid_argument("Network publication requires DFM pipes and owners");
        groups[owners[i]].push_back(pipes[i]);
    }
    for (const auto& group : groups) {
        auto& well = *group.first;
        const size_t np = well.n_phases, nv = engine.n_vars, nd = 2 * nv;
        const size_t old = well.dfm_connection_indices.size();
        if (old < size_t(well.num_segments - 1) || well.phases_vels.size() != np * old
            || well.phases_vels_ders.size() != np * old * nd)
            throw std::invalid_argument("Publish ordinary well pipe velocities before network links");
        size_t total = old;
        for (const auto* pipe : group.second) total += pipe->config().block_ids.size() - 1;
        std::vector<double> velocity(np * total), derivative(np * total * nd);
        auto indices = well.dfm_connection_indices;
        std::set<int> seen(indices.begin(), indices.end());
        for (size_t phase = 0; phase < np; ++phase) {
            std::copy_n(well.phases_vels.begin() + phase * old, old, velocity.begin() + phase * total);
            std::copy_n(well.phases_vels_ders.begin() + phase * old * nd, old * nd, derivative.begin() + phase * total * nd);
        }
        size_t offset = old;
        for (const auto* pipe : group.second) {
            const auto& c = pipe->config();
            const size_t nf = c.block_ids.size() - 1;
            if (size_t(c.n_phases) != np || pipe->phase_velocities().size() != np * nf
                || pipe->phase_velocity_derivatives().size() != np * nf * nd)
                throw std::invalid_argument("Network velocity layout does not match its owner");
            const auto signs = connection_signs(*pipe, engine);
            for (size_t edge = 0; edge < nf; ++edge) {
                if (!seen.insert(c.connection_ids[edge]).second) throw std::invalid_argument("Duplicate network connection ownership");
                const auto forward = engine.mesh->one_way_to_conn_index_forward[c.connection_ids[edge]];
                if (std::fabs(engine.mesh->tran[forward] - c.area) > 1e-12 * c.area)
                    throw std::invalid_argument("Network momentum area differs from mesh flux area");
                indices.push_back(c.connection_ids[edge]);
                for (size_t phase = 0; phase < np; ++phase) {
                    velocity[phase * total + offset + edge] = signs[edge] * pipe->phase_velocities()[phase * nf + edge];
                    for (size_t j = 0; j < nd; ++j) {
                        const size_t column = c.block_ids[edge] < c.block_ids[edge + 1] ? j : (j < nv ? j + nv : j - nv);
                        derivative[((phase * total + offset + edge) * nd) + j]
                            = signs[edge] * pipe->phase_velocity_derivatives()[(phase * nf + edge) * nd + column];
                    }
                }
            }
            offset += nf;
        }
        well.dfm_connection_indices = std::move(indices);
        well.phases_vels = std::move(velocity);
        well.phases_vels_ders = std::move(derivative);
    }
}

void apply_equipment_energy(const pipe_runtime& pipe, engine_base& engine, ms_well& well, double dt)
{
    const auto edges = pipe.equipment_edges();
    if (edges.empty()) return;
    const auto& c = pipe.config();
    const size_t nv = c.n_vars, nf = c.block_ids.size() - 1, nd = 2 * nv;
    if (!engine.Jacobian || engine.n_vars != c.n_vars || !std::isfinite(dt) || dt <= 0
        || pipe.equipment_power().size() != nf || pipe.equipment_power_derivatives().size() != nf * nd)
        throw std::invalid_argument("Equipment energy assembly requires current power and derivatives");
    const auto* rows = engine.Jacobian->get_rows_ptr();
    const auto* columns = engine.Jacobian->get_cols_ind();
    struct contribution { size_t block, left_slot, right_slot, edge; };
    std::vector<contribution> entries;
    for (const auto edge : edges) {
        const int left = c.block_ids[edge], right = c.block_ids[edge + 1];
        if (right == well.well_head_idx && well.control.get_well_control_type() != well_control_iface::NONE)
            throw std::invalid_argument("Equipment discharge cannot deposit work into a controlled wellhead row");
        if (left < 0 || right < 0 || size_t(std::max(left, right) + 1) * nv > engine.RHS.size())
            throw std::out_of_range("Equipment energy endpoint is outside the engine");
        size_t slots[2] = {size_t(-1), size_t(-1)};
        for (auto slot = rows[right]; slot < rows[right + 1]; ++slot) {
            if (columns[slot] == left) slots[0] = slot;
            if (columns[slot] == right) slots[1] = slot;
        }
        if (slots[0] == size_t(-1) || slots[1] == size_t(-1))
            throw std::invalid_argument("Equipment energy coupling is missing from the matrix sparsity");
        entries.push_back({size_t(right), slots[0], slots[1], edge});
    }
    // Work is deposited once into the discharge control volume: W -> kJ/day.
    auto* jac = engine.Jacobian->get_values();
    for (const auto& entry : entries) {
        const double factor = dt * 86.4;
        engine.RHS[entry.block * nv + nv - 1] -= factor * pipe.equipment_power()[entry.edge];
        for (size_t side = 0; side < 2; ++side) {
            const auto slot = side == 0 ? entry.left_slot : entry.right_slot;
            const auto row = (slot * nv + nv - 1) * nv;
            for (size_t v = 0; v < nv; ++v)
                jac[row + v] -= factor * pipe.equipment_power_derivatives()[entry.edge * nd + side * nv + v];
        }
    }
}

void apply_prescribed_injections(const pipe_runtime& pipe, engine_base& engine, double dt, double time)
{
    const auto& c = pipe.config();
    if (!engine.mesh || engine.n_vars != c.n_vars || !std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Invalid prescribed injection engine or timestep");
    std::vector<double> potential;
    for (int block : c.block_ids) {
        if (block < 0 || size_t(block) >= engine.mesh->cell_spe.size()
            || size_t(block + 1) * c.n_vars > engine.RHS.size())
            throw std::out_of_range("Injection block is outside the engine mesh");
        potential.push_back(engine.mesh->cell_spe[block]);
    }
    const auto residual = pipe.prescribed_injection_residual(time, potential);
    for (size_t i = 0; i < c.block_ids.size(); ++i) {
        if (!pipe.has_prescribed_injection(i)) continue;
        for (auto* well : engine.wells)
            if (well->well_head_idx == c.block_ids[i]
                && well->control.get_well_control_type() != well_control_iface::NONE)
                throw std::invalid_argument("Prescribed injection cannot modify a controlled wellhead row");
    }
    // Prescribed composition and enthalpy are state independent: their Jacobian is zero.
    for (size_t i = 0; i < c.block_ids.size(); ++i)
        for (int v = 0; v < c.n_vars; ++v)
            engine.RHS[size_t(c.block_ids[i]) * c.n_vars + v] += dt * residual[i * c.n_vars + v];
}

void apply_linear_ipr(const pipe_linear_ipr& ipr, engine_base& engine,
                      const std::vector<pipe_ipr_connection>& connections, double dt)
{
    const size_t nv = ipr.n_vars();
    if (!engine.mesh || !engine.Jacobian || engine.n_vars != int(nv) || !std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Invalid linear IPR assembly configuration");
    const auto* rows = engine.Jacobian->get_rows_ptr();
    const auto* cols = engine.Jacobian->get_cols_ind();
    struct entry { int blocks[2]; size_t slots[4]; std::vector<double> flux, derivative; };
    std::vector<entry> entries;
    for (const auto& c : connections) {
        entry e;
        e.blocks[0] = c.well_block; e.blocks[1] = c.reservoir_block;
        if (c.well_block == c.reservoir_block) throw std::invalid_argument("IPR endpoints must differ");
        for (int block : e.blocks) {
            if (block < 0 || size_t(block + 1) * nv > engine.X.size()
                || size_t(block + 1) * nv > engine.RHS.size() || size_t(block) >= engine.mesh->cell_spe.size())
                throw std::out_of_range("IPR endpoint is outside the engine mesh");
            for (auto* well : engine.wells)
                if (well->well_head_idx == block && well->control.get_well_control_type() != well_control_iface::NONE)
                    throw std::invalid_argument("IPR cannot modify a controlled wellhead row");
        }
        for (size_t side = 0; side < 2; ++side) for (size_t column = 0; column < 2; ++column) {
            size_t slot = size_t(-1);
            for (auto k = rows[e.blocks[side]]; k < rows[e.blocks[side] + 1]; ++k)
                if (cols[k] == e.blocks[column]) { slot = k; break; }
            if (slot == size_t(-1)) throw std::invalid_argument("IPR coupling is absent from matrix sparsity");
            e.slots[side * 2 + column] = slot;
        }
        const std::vector<double> well(engine.X.begin() + c.well_block * nv, engine.X.begin() + (c.well_block + 1) * nv);
        const std::vector<double> reservoir(engine.X.begin() + c.reservoir_block * nv, engine.X.begin() + (c.reservoir_block + 1) * nv);
        const double wp = engine.mesh->cell_spe[c.well_block], rp = engine.mesh->cell_spe[c.reservoir_block];
        e.flux = ipr.flux(c, well, reservoir, wp, rp);
        e.derivative = ipr.differentiate(c, well, reservoir, wp, rp, e.flux);
        entries.push_back(std::move(e));
    }
    // Complete all property evaluations and layout checks before mutating the system.
    auto* jac = engine.Jacobian->get_values();
    for (const auto& e : entries) for (size_t side = 0; side < 2; ++side) for (size_t row = 0; row < nv; ++row) {
        engine.RHS[size_t(e.blocks[side]) * nv + row] += dt * e.flux[side * nv + row];
        for (size_t column = 0; column < 2; ++column) for (size_t v = 0; v < nv; ++v)
            jac[(e.slots[side * 2 + column] * nv + row) * nv + v] +=
                dt * e.derivative[(side * nv + row) * (2 * nv) + column * nv + v];
    }
}
} // namespace

void pybind_pipe_runtime(py::module_& m)
{
    py::class_<pipe_ipr_thermodynamics, operator_set_evaluator_iface>(m, "pipe_ipr_thermodynamics")
        .def(py::init<operator_set_evaluator_iface*, int, bool>(), py::keep_alive<1, 2>())
        .def("evaluate", &pipe_ipr_thermodynamics::evaluate);
    py::class_<pipe_ipr_connection>(m, "pipe_ipr_connection")
        .def(py::init<>())
        .def_readwrite("well_block", &pipe_ipr_connection::well_block)
        .def_readwrite("reservoir_block", &pipe_ipr_connection::reservoir_block)
        .def_readwrite("rate_type", &pipe_ipr_connection::rate_type)
        .def_readwrite("pi", &pipe_ipr_connection::pi)
        .def_readwrite("offset", &pipe_ipr_connection::offset)
        .def_readwrite("intercept", &pipe_ipr_connection::intercept);
    py::class_<pipe_linear_ipr>(m, "pipe_linear_ipr")
        .def(py::init<int, int, bool, bool, double, std::vector<double>, std::vector<double>, operator_set_evaluator_iface*>(),
             py::keep_alive<1, 9>())
        .def("flux", &pipe_linear_ipr::flux)
        .def("derivatives", &pipe_linear_ipr::derivatives)
        .def("apply", &apply_linear_ipr);
    m.def("pipe_publish_network", &publish_network, py::call_guard<py::gil_scoped_release>());
    m.def("pipe_network_boundaries", [](const std::vector<pipe_runtime*>& pipes, const std::vector<std::array<int, 4>>& ports) {
        for (const auto& port : ports) {
            if (port[0] < 0 || size_t(port[0]) >= pipes.size() || port[2] < 0 || size_t(port[2]) >= pipes.size()
                || port[1] < 0 || port[1] > 1 || port[3] < 0 || size_t(port[3]) >= pipes[port[2]]->config().distances.size())
                throw std::invalid_argument("Invalid network continuation port");
            const auto& peer = *pipes[port[2]];
            if (std::fabs(pipes[port[0]]->config().area - peer.config().area) > 1e-12 * peer.config().area)
                throw std::invalid_argument("Series network ports must have equal areas");
        }
        for (const auto& port : ports) {
            const auto& peer = *pipes[port[2]];
            pipes[port[0]]->set_external_momentum(port[1], peer.accepted_momentum(port[3]), peer.config().distances[port[3]]);
        }
    }, py::call_guard<py::gil_scoped_release>());
    m.def("pipe_connection_indices", [](engine_base& engine, const std::vector<int>& blocks) {
        if (!engine.mesh || blocks.size() < 2) throw std::invalid_argument("Pipe connection lookup requires an initialized mesh");
        const auto& mesh = *engine.mesh;
        std::vector<int> result;
        for (size_t edge = 0; edge + 1 < blocks.size(); ++edge) {
            const auto range = std::equal_range(mesh.block_m.begin(), mesh.block_m.end(), blocks[edge]);
            int found = -1;
            for (auto it = range.first; it != range.second; ++it) {
                const size_t index = it - mesh.block_m.begin();
                if (mesh.block_p[index] != blocks[edge + 1] || !mesh.is_dfm_conn[index]) continue;
                if (found >= 0) throw std::invalid_argument("Ambiguous pipe edge; configure explicit connection IDs");
                found = mesh.conn_index_to_one_way[index];
            }
            if (found < 0) throw std::invalid_argument("Pipe segment pair has no DFM mesh connection");
            result.push_back(found);
        }
        return result;
    });
    py::class_<pipe_runtime_config>(m, "pipe_runtime_config")
        .def(py::init<>())
        .def_readwrite("n_vars", &pipe_runtime_config::n_vars)
        .def_readwrite("n_phases", &pipe_runtime_config::n_phases)
        .def_readwrite("n_components", &pipe_runtime_config::n_components)
        .def_readwrite("n_ops", &pipe_runtime_config::n_ops)
        .def_readwrite("thermal", &pipe_runtime_config::thermal)
        .def_readwrite("pressure_variable", &pipe_runtime_config::pressure_variable)
        .def_readwrite("pressure_operator", &pipe_runtime_config::pressure_operator)
        .def_readwrite("density_operator", &pipe_runtime_config::density_operator)
        .def_readwrite("saturation_operator", &pipe_runtime_config::saturation_operator)
        .def_readwrite("property_stride", &pipe_runtime_config::property_stride)
        .def_readwrite("control_property_segment", &pipe_runtime_config::control_property_segment)
        .def_readwrite("phase_indices", &pipe_runtime_config::phase_indices)
        .def_readwrite("property_indices", &pipe_runtime_config::property_indices)
        .def_readwrite("block_ids", &pipe_runtime_config::block_ids)
        .def_readwrite("connection_ids", &pipe_runtime_config::connection_ids)
        .def_readwrite("distances", &pipe_runtime_config::distances)
        .def_readwrite("transport_distances", &pipe_runtime_config::transport_distances)
        .def_readwrite("inclinations", &pipe_runtime_config::inclinations)
        .def_readwrite("perturbations", &pipe_runtime_config::perturbations)
        .def_readwrite("area", &pipe_runtime_config::area)
        .def_readwrite("perimeter", &pipe_runtime_config::perimeter)
        .def_readwrite("constant_ift", &pipe_runtime_config::constant_ift)
        .def_readwrite("enable_profile", &pipe_runtime_config::enable_profile)
        .def_readwrite("enable_drift", &pipe_runtime_config::enable_drift)
        .def_readwrite("exclude_control_properties", &pipe_runtime_config::exclude_control_properties)
        .def_readwrite("wang_friction", &pipe_runtime_config::wang_friction)
        .def_readwrite("numerical_derivatives", &pipe_runtime_config::numerical_derivatives)
        .def_readwrite("drift_flux", &pipe_runtime_config::drift_flux);
    py::class_<pipe_runtime>(m, "pipe_runtime")
        .def(py::init<pipe_runtime_config, operator_set_evaluator_iface*>(), py::keep_alive<1, 3>())
        .def("set_interfacial_tension", &pipe_runtime::set_interfacial_tension, py::keep_alive<1, 2>())
        .def("add_source", &pipe_runtime::add_source)
        .def("add_prescribed_injection", &pipe_runtime::add_prescribed_injection)
        .def("prescribed_injection_residual", &pipe_runtime::prescribed_injection_residual)
        .def("apply_prescribed_injections", &apply_prescribed_injections, py::call_guard<py::gil_scoped_release>())
        .def("clear_sources", &pipe_runtime::clear_sources)
        .def("add_pump", &pipe_runtime::add_pump)
        .def("add_compressor", &pipe_runtime::add_compressor, py::arg("interface"), py::arg("compressor"),
             py::arg("speed"), py::arg("inlet_properties"), py::arg("security_factor") = 1.0, py::keep_alive<1, 5>())
        .def("apply_equipment_energy", &apply_equipment_energy, py::call_guard<py::gil_scoped_release>())
        .def("reset", &pipe_runtime::reset)
        .def("accept", &pipe_runtime::accept)
        .def_property_readonly("accepted_steps", &pipe_runtime::accepted_steps)
        .def("evaluate", [](pipe_runtime& pipe, const std::vector<double>& old_states,
                const std::vector<double>& states, double dt, double time, int iteration,
                bool update_attempt, bool derivatives, const std::vector<double>& operators) {
            pipe.evaluate(old_states, states, dt, time, iteration, update_attempt, derivatives, operators);
        }, py::call_guard<py::gil_scoped_release>())
        .def("evaluate_engine", &evaluate_engine, py::call_guard<py::gil_scoped_release>())
        .def("evaluate_network", &evaluate_states, py::call_guard<py::gil_scoped_release>())
        .def("set_plenum_segment", &pipe_runtime::set_plenum_segment)
        .def("set_outflow_boundary", &pipe_runtime::set_outflow_boundary)
        .def("configure_well_boundary", &configure_well_boundary)
        .def_property_readonly("block_ids", [](const pipe_runtime& pipe) { return pipe.config().block_ids; })
        .def("publish", &publish)
        .def("phase_velocities", [](const pipe_runtime& pipe) { return copy_array(pipe.phase_velocities()); })
        .def("phase_velocity_derivatives", [](const pipe_runtime& pipe) { return copy_array(pipe.phase_velocity_derivatives()); })
        .def("effective_velocities", [](const pipe_runtime& pipe) {
            auto value = pipe.candidate().gas_velocity;
            const auto& liquid = pipe.candidate().liquid_velocity;
            value.insert(value.end(), liquid.begin(), liquid.end());
            for (double& v : value) v *= 86400;
            return copy_array(value);
        })
        .def("diagnostic", [](const pipe_runtime& pipe, const std::string& name) {
            const auto& state = pipe.candidate();
            if (name == "vG") return copy_array(state.gas_velocity);
            if (name == "vL") return copy_array(state.liquid_velocity);
            if (name == "vM") return copy_array(state.mixture_velocity);
            if (name == "rhoM_face") return copy_array(state.density);
            if (name == "rhoM_vM") return copy_array(state.mass_flux);
            if (name == "C00") return copy_array(pipe.profile());
            if (name == "vD0") return copy_array(pipe.drift());
            if (name == "face_properties") return copy_array(pipe.face_properties());
            if (name == "properties") return copy_array(state.properties);
            if (name == "left_transport") return copy_array(pipe.left_transport());
            if (name == "right_transport") return copy_array(pipe.right_transport());
            if (name == "equipment_power") return copy_array(pipe.equipment_power());
            if (name == "equipment_pressure") return copy_array(pipe.equipment_pressure());
            if (name == "compressor_pressure_ratios") return copy_array(pipe.compressor_pressure_ratios());
            if (name == "compressor_temperature_ratios") return copy_array(pipe.compressor_temperature_ratios());
            if (name == "compressor_surge_volume_rates") return copy_array(pipe.compressor_surge_volume_rates());
            if (name == "equipment_power_derivatives") return copy_array(pipe.equipment_power_derivatives());
            throw std::invalid_argument("Unknown native pipe diagnostic");
        });
}
