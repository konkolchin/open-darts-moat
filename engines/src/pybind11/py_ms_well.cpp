#ifdef PYBIND11_ENABLED

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <optional>

#include "py_globals.h"
#include "ms_well.h"
#include <pybind11/stl.h>

namespace py = pybind11;

/// Writable zero-copy view of v with the given C-order shape; owner is its numpy base, which keeps v alive
/// (a pointer without a base would be copied).
static py::array_t<value_t> view(py::object owner, std::vector<value_t>& v, std::vector<py::ssize_t> shape)
{
    std::vector<py::ssize_t> strides(shape.size());
    py::ssize_t s = sizeof(value_t);
    for (size_t d = shape.size(); d-- > 0;) { strides[d] = s; s *= shape[d]; }
    if (s != (py::ssize_t)(v.size() * sizeof(value_t)))
        throw std::runtime_error("DFM view shape does not match the engine buffer; call engine.init first");
    return py::array_t<value_t>(shape, strides, v.data(), owner);
}

/// Property of a buffer that engine.init sizes: the getter returns a flat view, the setter copies in a flat array of the same size.
static void def_view_property(py::class_<ms_well>& cls, const char* name, std::vector<value_t> ms_well::*field, const char* doc)
{
    cls.def_property(name,
        [field](py::object self) {
            std::vector<value_t>& v = self.cast<ms_well&>().*field;
            return view(self, v, { (py::ssize_t)v.size() });
        },
        [field, name](ms_well& w, py::array_t<value_t, py::array::c_style | py::array::forcecast> a) {
            std::vector<value_t>& v = w.*field;
            if (a.ndim() != 1 || (size_t)a.size() != v.size())
                throw std::invalid_argument(std::string(name) + " takes a flat array of " + std::to_string(v.size()) +
                    " entries, not one of shape " + std::string(py::str(a.attr("shape"))));
            std::copy_n(a.data(), v.size(), v.begin());
        },
        doc);
}

static const std::pair<const char*, value_t dfm_params::*> dfm_reals[] = { { "area", &dfm_params::area },
    { "kappa", &dfm_params::kappa }, { "diam", &dfm_params::diam }, { "rough_rel", &dfm_params::rough_rel },
    { "re_lo", &dfm_params::re_lo }, { "re_hi", &dfm_params::re_hi }, { "clip_eps", &dfm_params::clip_eps },
    { "v_eps", &dfm_params::v_eps }, { "s_eps", &dfm_params::s_eps } };
static const std::pair<const char*, uint8_t dfm_params::*> dfm_bytes[] = { { "drift_model", &dfm_params::drift_model },
    { "friction_model", &dfm_params::friction_model }, { "safeguard", &dfm_params::safeguard },
    { "props_mode", &dfm_params::props_mode } };

static void set_dfm_params(dfm_well& d, py::kwargs kw)
{
    for (auto item : kw)
    {
        const std::string key = py::str(item.first);
        auto real = std::find_if(std::begin(dfm_reals), std::end(dfm_reals), [&](auto& f) { return key == f.first; });
        auto byte = std::find_if(std::begin(dfm_bytes), std::end(dfm_bytes), [&](auto& f) { return key == f.first; });
        if (real != std::end(dfm_reals))
            d.P.*real->second = item.second.cast<value_t>();
        else if (byte != std::end(dfm_bytes))
            d.P.*byte->second = item.second.cast<uint8_t>();
        else if (key == "c")
        {
            const py::sequence c = item.second.cast<py::sequence>();
            if (c.size() > std::size(d.P.c))
                throw std::invalid_argument("dfm_params.c holds at most 16 constants");
            std::fill(std::begin(d.P.c), std::end(d.P.c), 0.0);
            for (size_t i = 0; i < c.size(); i++)
                d.P.c[i] = c[i].cast<value_t>();
        }
        else
            throw std::invalid_argument("dfm_params has no constant " + key);
    }
}

static py::dict dfm_params_dict(const dfm_well& d)
{
    py::dict out;
    for (const auto& [name, field] : dfm_reals)
        out[name] = d.P.*field;
    for (const auto& [name, field] : dfm_bytes)
        out[name] = d.P.*field;
    py::list c;
    for (value_t x : d.P.c)
        c.append(x);
    out["c"] = c;
    return out;
}

/// Property of a (rows, n_if) array of a dfm_well as a writable zero-copy view
template <std::vector<value_t> dfm_well::*field>
static py::array_t<value_t> dfm_rows(py::object self, index_t rows)
{
    dfm_well& d = self.cast<dfm_well&>();
    return view(self, d.*field, { (py::ssize_t)rows, (py::ssize_t)d.n_if });
}

static py::array_t<int8_t> int8_copy(const std::vector<int8_t>& v)
{
    return py::array_t<int8_t>(std::vector<py::ssize_t>{ (py::ssize_t)v.size() }, v.data());
}

static void pybind_dfm_well(py::module& m)
{
    using namespace pybind11::literals;
    using float_array = py::array_t<value_t, py::array::c_style | py::array::forcecast>;

    py::class_<dfm_well>(m, "dfm_well", "Drift-flux-model data of a DFM well (ms_well.dfm); engine.init sizes it")
        .def(py::init<>())
        .def("allocate",
            [](dfm_well& d, index_t n_seg, index_t nph, index_t n_vars, index_t n_ops, index_t sat_op, index_t grav_op,
                index_t pres_op, index_t p_var) {
                d.allocate(n_seg, nph, dfm_layout{ n_vars, n_ops, sat_op, grav_op, pres_op, p_var });
            },
            "Size the arrays of a well without an engine, for the operator layout given", "n_seg"_a, "nph"_a,
            "n_vars"_a, "n_ops"_a, "sat_op"_a, "grav_op"_a, "pres_op"_a, "p_var"_a = 0)
        .def_readonly("n_seg", &dfm_well::n_seg)
        .def_readonly("n_if", &dfm_well::n_if)
        .def_readonly("nph", &dfm_well::nph)
        .def_readonly("level", &dfm_well::level, "Policy in force in this attempt after fallbacks")
        .def_readonly("n_fallback", &dfm_well::n_fallback, "Level drops in this attempt")
        .def_readonly("lag_valid", &dfm_well::lag_valid, "Whether lag belongs to the current attempt")
        .def_readwrite("native", &dfm_well::native, "Whether the engine evaluates the well in C++")
        .def_readwrite("exclude_top", &dfm_well::exclude_top, "Whether interface 0 takes segment-1 properties")
        .def_readwrite("fallback", &dfm_well::fallback,
            "Whether a failed evaluation at an implicit level drops one level at a time (F|C|A to F|C to 0, "
            "F|A to F to 0); else the assembly fails")
        .def_readwrite("policy", &dfm_well::policy, "Momentum lag policy; commit_static checks it")
        .def_readwrite("dense", &dfm_well::dense, "Whether the well has a dense block; set before the mesh is built")
        .def_property_readonly("mobile",
            [](const dfm_well& d) { return py::make_tuple(d.mobile[0], d.mobile[1], d.mobile[2]); },
            "Engine phases of G and L, or of G, L_a and L_b (-1: none)")
        .def("set_mobile_phases", &dfm_well::set_mobile_phases, "g"_a, "l"_a, "lb"_a = -1)
        .def("set_params", &set_dfm_params, "Set constants of dfm_params by name (c: up to 16 values)")
        .def_property_readonly("params", &dfm_params_dict, "Constants of dfm_params by name")
        .def("commit_lag", &dfm_well::commit_lag, "Declare lag and bmom those of the current attempt")
        .def("commit_iterate", &dfm_well::commit_iterate, "Commit the flow signs of the last evaluation")
        .def("commit_static", &dfm_well::commit_static, "Check the static data after a change")
        .def_property_readonly("geom", [](py::object self) { return dfm_rows<&dfm_well::geom>(self, N_GEO); },
            "(3, n_if) view: z_p - z_m [m] | g cos(theta) [m/s2] | closure inclination factor")
        .def_property_readonly("lag", [](py::object self) { return dfm_rows<&dfm_well::lag>(self, N_LAG); },
            "(11, n_if) view of the lagged terms of the attempt: C00 | vD0 [m/s] | w0 [s] | S_m [kg/m2/s2] | ...")
        .def_property_readonly("out", [](py::object self) { return dfm_rows<&dfm_well::out>(self, N_OUT); },
            "(13, n_if) view of the last evaluation: vG, vL, vM [m/s] | G [kg/m2/s] | rho_M [kg/m3] | sG, sL | "
            "rho_G, rho_L [kg/m3] | C0, vD [m/s] | ...")
        .def_property_readonly("bmom", [](py::object self) { return view(self, self.cast<dfm_well&>().bmom, {2, 3}); },
            "(2, 3) view: per-phase momentum flux at the top and bottom exterfaces [kg m/s2]")
        .def("enable_heat", &dfm_well::enable_heat, "Assemble lateral heat from heat, after engine.init")
        .def_property_readonly("heat",
            [](py::object self) {
                dfm_well& d = self.cast<dfm_well&>();
                return view(self, d.heat, { (py::ssize_t)(d.heat.empty() ? 0 : 2), (py::ssize_t)d.n_seg });
            },
            "(2, n_seg) view after enable_heat, else empty: conductance C(t + dt) [kJ/day/K] | T_earth [K]")
        .def_property_readonly("fi",
            [](py::object self) {
                std::vector<value_t>& v = self.cast<dfm_well&>().fi;
                return view(self, v, { (py::ssize_t)v.size() });
            },
            "Flat view of the factors of a dense well, empty otherwise: J_GG 4 n_if | dG/dX [n_seg][n_vars][n_if] | "
            "dv/dG [nph][n_if] [m/day per kg/m2/s] | u [n_if][upper | lower segment][nph][n_vars] [per m/day]")
        .def_property_readonly("flow_sign", [](const dfm_well& d) { return int8_copy(d.flow_sign); },
            "Copy of the committed flow signs")
        .def_property_readonly("flow_sign_cur", [](const dfm_well& d) { return int8_copy(d.flow_sign_cur); },
            "Copy of the flow signs of the last evaluation")
        .def_property_readonly("fi_dir", [](const dfm_well& d) { return int8_copy(d.fi_dir); },
            "Copy of a dense well's upwind directions [nph][n_if] of its last fully implicit evaluation ('upwind'): "
            "+-1 frozen (or re-frozen where the phase has no momentum flux on the face's stencil), +-(2 + k) re-frozen "
            "by re-check k; then the LU row swaps [n_if]")
        .def("evaluate",
            [](dfm_well& d, float_array X, float_array op_vals, float_array op_ders, value_t dt,
                std::optional<uint8_t> level) {
                const index_t nv = d.L.n_vars, no = d.L.n_ops, ns = d.n_seg;
                if (X.size() != ns * nv || op_vals.size() != ns * no || op_ders.size() != ns * no * nv)
                    throw std::invalid_argument("evaluate takes X, op_vals and op_ders of " + std::to_string(ns) +
                        " segments, " + std::to_string(nv) + " variables and " + std::to_string(no) + " operators");
                py::array_t<value_t> vel(std::vector<py::ssize_t>{ d.nph * d.n_if });
                py::array_t<value_t> der(std::vector<py::ssize_t>{ d.nph * d.n_if * 2 * nv });
                d.evaluate(X.data(), op_vals.data(), op_ders.data(), dt, level.value_or(d.policy),
                    vel.mutable_data(), der.mutable_data());
                return py::make_tuple(vel, der);
            },
            "Evaluate the velocities [m/day] and their derivatives at a level (default policy) in the layout of "
            "ms_well.phases_vels(_ders) from the well's segment states, operator values and derivatives, dt [day]; "
            "writes out and flow_sign_cur, at a fully implicit level also fi and fi_dir, commits nothing",
            "X"_a, "op_vals"_a, "op_ders"_a, "dt"_a, "level"_a = py::none());
}

/// Test entry points of the friction law and the drift-flux closures of the implicit momentum presets
static void pybind_dfm_closures(py::module& m)
{
    using namespace pybind11::literals;
    using float_array = py::array_t<value_t, py::array::c_style | py::array::forcecast>;
    auto vec = [](py::ssize_t n) { return py::array_t<value_t>(std::vector<py::ssize_t>{ n }); };
    auto faces = [](const float_array& Q, std::initializer_list<const float_array*> per_face) {
        if (Q.ndim() != 2 || Q.shape(1) != 6)
            throw std::invalid_argument("Q takes the columns G, sG, sL, rhoG, rhoL, rhoM of each face");
        for (const float_array* a : per_face)
            if (a->size() != Q.shape(0))
                throw std::invalid_argument("every per-face array needs one value per row of Q");
        return (index_t)Q.shape(0);
    };

    py::module_ t = m.def_submodule("dfm_closures",
        "Test entry points of the C++ friction law and drift-flux closures of DFM wells");
    t.def("friction",
        [vec](float_array Re, py::kwargs params) {
            dfm_well d;
            set_dfm_params(d, params);
            auto phi = vec(Re.size()), dphi = vec(Re.size());
            dfm_test_friction(d.P, (index_t)Re.size(), Re.data(), phi.mutable_data(), dphi.mutable_data());
            return py::make_tuple(phi, dphi);
        },
        "phi = f Re and dphi/dRe at each Re for the constants of dfm_well.set_params, from a cold Colebrook start",
        "Re"_a);
    t.def("colebrook_u",
        [vec](float_array Re, value_t rr, value_t u) {
            auto out = vec(Re.size());
            for (py::ssize_t i = 0; i < Re.size(); i++)
                out.mutable_data()[i] = dfm_test_colebrook_u(Re.data()[i], rr, u);
            return out;
        },
        "u = f^-1/2 of the Colebrook-White Fanning factor at each Re, from the start u", "Re"_a, "rr"_a, "u"_a);
    t.def("closure",
        [vec, faces](float_array Q, float_array sig, float_array mul, float_array incl, py::kwargs params) {
            const index_t n = faces(Q, { &sig, &mul, &incl });
            dfm_well d;
            set_dfm_params(d, params);
            auto C0 = vec(n), vd = vec(n);
            py::array_t<value_t> dC0(std::vector<py::ssize_t>{ n, 5 }), dvd(std::vector<py::ssize_t>{ n, 5 });
            dfm_test_closure(d.P, n, Q.data(), sig.data(), mul.data(), incl.data(), C0.mutable_data(),
                vd.mutable_data(), dC0.mutable_data(), dvd.mutable_data());
            return py::make_tuple(C0, vd, dC0, dvd);
        },
        "C0*, v_d* [m/s] and their partials (n, 5) over (G, sG, sL, rhoG, rhoL) of the current closure of the "
        "constants of dfm_well.set_params at the faces Q (n, 6): G, sG, sL, rhoG, rhoL and rhoM, with the lagged "
        "sigma, mu_L and GEO_INCL of each face",
        "Q"_a, "sig"_a, "mul"_a, "incl"_a);
    t.def("split",
        [vec, faces](float_array Q, float_array sig, float_array mul, float_array incl, py::object lagged,
            py::kwargs params) {
            const index_t n = faces(Q, { &sig, &mul, &incl });
            dfm_well d;
            set_dfm_params(d, params);
            float_array C00, vD0;
            if (!lagged.is_none())
            {
                C00 = lagged.cast<py::tuple>()[0].cast<float_array>(), vD0 = lagged.cast<py::tuple>()[1].cast<float_array>();
                faces(Q, { &C00, &vD0 });
            }
            auto vG = vec(n), vL = vec(n), C0 = vec(n), vd = vec(n);
            py::array_t<value_t> dvG(std::vector<py::ssize_t>{ n, 5 }), dvL(std::vector<py::ssize_t>{ n, 5 });
            dfm_test_split(d.P, n, Q.data(), sig.data(), mul.data(), incl.data(), lagged.is_none() ? nullptr : C00.data(),
                lagged.is_none() ? nullptr : vD0.data(), vG.mutable_data(), vL.mutable_data(), C0.mutable_data(),
                vd.mutable_data(), dvG.mutable_data(), dvL.mutable_data());
            return py::make_tuple(vG, vL, C0, vd, dvG, dvL);
        },
        "v_G, v_L [m/s] of the mobile-normalised split at the faces of closure, the liquid-weighted C0 and v_d it "
        "used, and the partials (n, 5) of v_G and v_L, with the current closure or, with lagged = (C00, vD0), the "
        "lagged one",
        "Q"_a, "sig"_a, "mul"_a, "incl"_a, "lagged"_a = py::none());
}

void pybind_ms_well(py::module& m)
{
    using namespace pybind11::literals;
    pybind_dfm_well(m);
    pybind_dfm_closures(m);

    py::class_<ms_well> ms_well_class(
        m, "ms_well",
        "Multisegment well, modeled as an extension of the reservoir");

    ms_well_class
        .def(py::init<>())
        // methods
        .def("init_physics", &ms_well::init_physics,
            "Initialize well physics",
            "n_vars"_a, "n_ops"_a, "phase_names"_a,
            "well_ctrl_etor"_a, "thermal_var_etor"_a,
            "thermal"_a = 0, py::keep_alive<1, 6>())
        .def("init_mech_physics", &ms_well::init_mech_physics,
            "Initialize well physics for poromechanics",
            "N_VARS"_a, "P_VAR"_a, "n_vars"_a, "n_ops"_a, "phase_names"_a,
            "well_ctrl_etor"_a, "thermal_var_etor"_a,
            "thermal"_a = 0, py::keep_alive<1, 8>())

        // properties
        .def_readwrite("name", &ms_well::name)
        .def_readwrite("ms_type", &ms_well::ms_type)

        .def_readwrite("segment_volume", &ms_well::segment_volume)
        .def_readwrite("well_transmissibility", &ms_well::well_transmissibility)
        .def_readwrite("well_head_depth", &ms_well::well_head_depth)
        .def_readwrite("well_body_depth", &ms_well::well_body_depth)
        .def_readwrite("segment_depth_increment",
            &ms_well::segment_depth_increment)
        .def_readwrite("segment_diameter", &ms_well::segment_diameter)
        .def_readwrite("segment_roughness", &ms_well::segment_roughness)

        .def_readwrite("segment_volumes", &ms_well::segment_volumes)
        .def_readwrite("segment_depths", &ms_well::segment_depths)
        .def_readwrite("num_segments", &ms_well::num_segments)

        .def_readonly("well_head_idx", &ms_well::well_head_idx)
        .def_readonly("well_body_idx", &ms_well::well_body_idx)
        .def_readonly("well_bottom_idx", &ms_well::well_bottom_idx)

        .def_readwrite("perforations", &ms_well::perforations)
        // For lateral heat transfer in DFM wells
        .def_readwrite("with_lateral_heat_transfer", &ms_well::with_lateral_heat_transfer)
        .def_readwrite("connections_for_lateral_heat_transfer", &ms_well::connections_for_lateral_heat_transfer)
        .def_readwrite("Xhistory_well_default", &ms_well::Xhistory_well_default)

        .def_readwrite("control", &ms_well::control)
        .def_readwrite("constraint", &ms_well::constraint)

        .def_readwrite("init_state", &ms_well::init_state)

        .def("set_bhp_control", &ms_well::set_bhp_control)
        .def("set_bhp_constraint", &ms_well::set_bhp_constraint)
        .def("set_rate_control", &ms_well::set_rate_control)
        .def("set_rate_constraint", &ms_well::set_rate_constraint);

    def_view_property(ms_well_class, "phases_vels", &ms_well::phases_vels,
        "DFM well: [nph * n_if] phase velocities at the interfaces, phase-major [m/day], positive from segment m to m + 1");
    def_view_property(ms_well_class, "phases_vels_ders", &ms_well::phases_vels_ders,
        "DFM well: [nph * n_if * 2 * n_vars] derivatives of phases_vels, [phase][interface][segment m | m + 1][var]");
    ms_well_class.def_property_readonly("dfm", [](ms_well& w) -> dfm_well& { return w.dfm; },
        py::return_value_policy::reference_internal, "DFM well data");

    py::enum_<ms_well::MS_Type>(ms_well_class, "MS_Type")
        .value("EPM", ms_well::MS_Type::EPM)
        .value("DFM", ms_well::MS_Type::DFM)
        .export_values();
}
#endif // PYBIND11_ENABLED
