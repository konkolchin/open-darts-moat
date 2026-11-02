#ifndef DFM_WELL_H
#define DFM_WELL_H

#include <array>
#include <cstdint>
#include <vector>

#include "globals.h"

#ifdef __CUDACC__
#define DFM_HD __host__ __device__
#else
#define DFM_HD
#endif

/// Status bits of an interface evaluation and of the fully implicit stages, kept per interface in
/// engine_base::dfm_if_status
enum dfm_status : uint8_t { DFM_OK = 0, DFM_MAXIT = 1, DFM_PIVOT = 2, DFM_NONFINITE = 4, DFM_DAMP = 8, DFM_DIRS = 16 };

/// Operator layout and pressure index read by the DFM kernel, the IPR and the heat loop; the engine sets it at init.
struct dfm_layout
{
    index_t n_vars = 0, n_ops = 0, sat_op = 0, grav_op = 0, pres_op = 0, p_var = 0, temp_op = 0, enth_op = 0,
            dens_op = 0;
};

enum dfm_geom_row : index_t { GEO_DZ, GEO_GCOS, GEO_INCL, N_GEO };
/// semi_explicit reads LAG_C00..LAG_SM; LAG_GN..LAG_SIG0 serve the implicit presets, LAG_MUG0..LAG_AL the 'mixed'
/// momentum properties
enum dfm_lag_row : index_t { LAG_C00, LAG_VD0, LAG_W0, LAG_SM, LAG_GN, LAG_MUM0, LAG_MUL0, LAG_SIG0, LAG_MUG0, LAG_AG,
                             LAG_AL, N_LAG };
/// later rows append after OUT_NIT
enum dfm_out_row : index_t { OUT_VG, OUT_VL, OUT_VM, OUT_G, OUT_RHOM, OUT_SG, OUT_SL, OUT_RHOG, OUT_RHOL, OUT_C0,
                             OUT_VD, OUT_RF, OUT_NIT, N_OUT };
/// Terms of the face momentum residual that a policy takes at the current Newton iterate; 0 is semi_explicit
enum dfm_policy_bit : uint8_t { POL_FRICTION = 1, POL_CLOSURES = 2, POL_ACCEL = 4, POL_UPWIND = 8 };
/// Level after a failed evaluation at level: F|C|A -> F|C -> 0 and F|A -> F -> 0 (POL_UPWIND drops with POL_ACCEL)
DFM_HD inline uint8_t dfm_fallback_level(uint8_t level)
{
    return (level & POL_ACCEL) ? uint8_t(level & (POL_FRICTION | POL_CLOSURES)) : uint8_t(0);
}

/// Friction, closure and mixed-property constants of one well, written by Pipe.bind_engine through set_params.
/// clip_eps, v_eps, s_eps: width of the smoothed clips, |v_M| smoothing [m/s] and width of the liquid weight, with
/// s_eps >= clip_eps: near flooding the clips leave C0*(s_G = 1) - 1 = O(clip_eps), which the liquid weight carries
/// into v_L as clip_eps/s_eps. drift_model 0 shi_t2well, 1 tang_2019; friction_model 0 colebrook_white, 1 wang_2014;
/// safeguard 1 (0 in FD tests); props_mode 1 = 'mixed'. c[]: shi_t2well Cmax, B, a1, a2, Fv, Cku, Cw, Xm1, Xm2, Gm1,
/// Gm2, alpha, lambda; tang_2019 A, B, a1, a2, N1..N4, m1..m3.
struct dfm_params
{
    value_t area, kappa, diam, rough_rel, re_lo, re_hi, clip_eps, v_eps, s_eps;
    uint8_t drift_model = 0, friction_model = 0, safeguard = 1, props_mode = 0;
    value_t c[16];
};

/// Drift-flux-model (DFM) data of one well, owned by ms_well. Engine init sizes every array once and a re-init
/// refills the same buffers, so numpy views stay valid. Segment 0 is the wellhead block (well_head_idx);
/// interface m joins segments m and m + 1, and a positive velocity points from m to m + 1.
struct dfm_well
{
    index_t n_seg = 0, n_if = 0, nph = 0;
    dfm_layout L;
    std::array<index_t, 3> mobile{-1, -1, -1}; ///< engine phases of G and L, or of G, L_a and L_b
    bool native = false;                       ///< engine_base::evaluate_dfm_wells evaluates this well
    bool exclude_top = false;                  ///< interface 0 takes segment-1 properties
    bool fallback = true; ///< a failed evaluation at an implicit level drops one level at a time (dfm_fallback_level)
    uint8_t policy = 0;                        ///< momentum lag policy: 0, F, F|C, F|A or F|C|A, U only with A
    uint8_t level = 0;                         ///< policy in force in this attempt after fallbacks; reset by commit_lag
    bool dense = false; ///< fully implicit well with a dense Jacobian block; set before the mesh is built
    dfm_params P{};
    std::vector<value_t> geom; ///< (N_GEO, n_if): z_p - z_m [m] | g cos(theta) [m/s2] | closure inclination factor
    /// (N_LAG, n_if): C00 | vD0 [m/s] | w0 [s] | S_m [kg/m2/s2] | G^n [kg/m2/s] | muM^n, muL^n [Pa s] |
    /// sigma^n [N/m] | muG^n [Pa s] | a_G^n, a_L^n
    std::vector<value_t> lag;
    std::vector<value_t> bmom;         ///< (2, 3): per-phase momentum flux at the top and bottom exterfaces [kg m/s2]
    std::vector<int8_t> flow_sign;     ///< [n_if] committed sign of G
    std::vector<int8_t> flow_sign_cur; ///< [n_if] sign of G at the last evaluation where |G| > rho_M v_eps, else 0
    index_t n_fallback = 0;            ///< level drops in this attempt
    /// dense wells: jgg 4 n_if | dGdX n_if n_seg n_vars | dvdG nph n_if | u 2 n_if nph n_vars, with
    /// dGdX[(s n_vars + v) n_if + f] = dG_f/dX_{s,v}, dvdG[p n_if + f] = dv_{p,f}/dG_f [m/day per kg/m2/s] and
    /// u[((2 f + side) nph + p) n_vars + e] = d(equation e of segment f + side)/dv_{p,f} [per m/day]
    std::vector<value_t> fi;
    std::vector<int8_t> fi_dir; ///< dense wells: nph n_if frozen upwind directions, then n_if LU row swaps
    bool lag_valid = false;     ///< lag belongs to the current attempt; set by commit_lag, cleared by post_newtonloop
    index_t lag_epoch = 0;      ///< incremented by commit_lag
    index_t static_epoch = 0;   ///< incremented by commit_static
    /// (N_OUT, n_if): vG, vL, vM [m/s] | G [kg/m2/s] | rho_M [kg/m3] | s_G, s_L | rho_G, rho_L [kg/m3] | C0, vD [m/s]
    /// used | |R|/(rho_M g) | face-solve iterations
    std::vector<value_t> out;
    std::vector<value_t> heat; ///< (2, n_seg) after enable_heat(), else empty: C(t + dt) [kJ/day/K] | T_earth [K]

    /// Size the arrays at the first call and refill their buffers at a later one: lag and geom NaN, bmom, out, heat and
    /// both sign rows 0, fi and fi_dir only for a dense well; level = policy, no fallbacks, lag_valid false. Throws for
    /// other sizes than the first call's, and for a layout the kernel would read outside the arrays of evaluate
    void allocate(index_t n_seg_, index_t nph_, const dfm_layout& L_);
    /// Size heat at the first call, at zero conductances, and keep its buffer at a later one; throws before allocate
    void enable_heat();
    /// Set the engine phases of G and L, or of G, L_a and L_b
    void set_mobile_phases(index_t g, index_t l, index_t l2 = -1);
    /// Declare lag (and bmom) this attempt's: lag_valid, lag_epoch + 1, level = policy, no fallbacks, both sign rows 0
    void commit_lag();
    /// Commit the flow signs of the last evaluation: flow_sign = flow_sign_cur
    void commit_iterate() { flow_sign = flow_sign_cur; }
    /// Check the static data after a change and increment static_epoch; throws for a policy the kernel does not
    /// evaluate, a fully implicit policy on a well that was not dense when allocated, unset mobile phases, or
    /// constants that the current friction, closures or momentum flux cannot evaluate
    void commit_static();
    /// Evaluate interface m at level lvl into vel and der, in the layout of ms_well::phases_vels(_ders), and into out
    /// and flow_sign_cur; X, vals and ders: state, operator values and derivatives of the well's segments, dt_s [s]
    /// @return dfm_status bits, DFM_NONFINITE if a velocity or derivative of m is not finite
    uint8_t evaluate_face(index_t m, const value_t* X, const value_t* vals, const value_t* ders, value_t dt_s,
                          uint8_t lvl, value_t* vel, value_t* der);
    /// Evaluate the dense well at a level lvl with POL_ACCEL as a whole, with the arguments of evaluate_face, also
    /// into the factors in fi and the directions and row swaps in fi_dir
    /// @return dfm_status bits of the well, DFM_NONFINITE if a velocity, derivative or factor is not finite
    uint8_t evaluate_fi(const value_t* X, const value_t* vals, const value_t* ders, value_t dt_s, uint8_t lvl,
                        value_t* vel, value_t* der);
    /// @return DFM_NONFINITE if a velocity or derivative of interface m in vel and der is not finite, else DFM_OK
    uint8_t check_face(index_t m, const value_t* vel, const value_t* der) const;
    /// Evaluate every interface at level lvl as evaluate_face or evaluate_fi does, dt [day]; commits nothing; throws
    /// for unset mobile phases or a level that commit_static would not accept as a policy
    /// @return dfm_status bits of all interfaces
    uint8_t evaluate(const value_t* X, const value_t* vals, const value_t* ders, value_t dt, uint8_t lvl,
                     value_t* vel, value_t* der);
    /// The u of interface m in the row of its upper (side 0) or lower (side 1) segment, [nph][n_vars] in fi, or
    /// nullptr for a well without fi (not dense)
    value_t* fi_u(index_t m, index_t side)
    {
        return fi.empty() ? nullptr : &fi[(4 + n_seg * L.n_vars + nph) * n_if + (2 * m + side) * nph * L.n_vars];
    }
    /// Dense well: add the non-local blocks of each row r, sum over the faces f of r with s not in {f, f + 1} and the
    /// phases p of u (dv_{p,f}/dG_f)(dG_f/dX_s), from the factors in fi, to the Jacobian values jac (blocks of n_vars x
    /// n_vars, row-major), whose block (r, s) is at index diag[r] - r + s
    void add_nonlocal(value_t* jac, const index_t* diag);
    /// Add the lateral heat of the segments from first on to their energy rows, the last of each block: -C (T_earth - T)
    /// dt to the residual rhs of the well and C dt dT/dX to the diagonal blocks of the Jacobian values jac, with T the
    /// temperature operator in vals and ders, the operators of the well's segments, and diag the Jacobian diagonal of
    /// the well's blocks
    void add_heat(index_t first, const value_t* vals, const value_t* ders, value_t dt, value_t* rhs, value_t* jac,
                  const index_t* diag) const;
};

/// Add the source rates src [n_vars] of one block, times dt, to its residual rows rhs [n_vars]. Defined in dfm_well.cpp:
/// contracted into an FMA, as an engine TU could, the sum would round differently from a separate product and sum.
void dfm_add_source(value_t* rhs, const value_t* src, index_t n_vars, value_t dt);

/// Unit of the total rate of a linear IPR connection, per day: kmol, kg, or m3 at upstream conditions
enum dfm_ipr_basis : uint8_t { IPR_MOLAR, IPR_MASS, IPR_VOLUMETRIC, N_IPR_BASIS };
/// n_vars of a NC = 30 thermal super engine
constexpr index_t DFM_MAX_VARS = 31;

/// Linear IPR connection between a well block and a reservoir block: the total rate, positive from the well into the
/// reservoir, is intercept + pi (p_well - p_res - offset)
struct dfm_ipr
{
    index_t well_block, res_block;
    value_t pi, offset, intercept;
    uint8_t basis;
    index_t jac_ww = -1, jac_wr = -1, jac_rw = -1, jac_rr = -1; ///< Jacobian blocks (row, column) of well w and reservoir r
};

/// What the linear IPR connections of an engine read besides the state and the operators
struct dfm_ipr_fluid
{
    dfm_layout L;
    index_t nc = 0, nph = 0;
    bool h_is_state = false;     ///< the last variable is the molar enthalpy: state_spec PH, not PS
    value_t z_min = 0;           ///< the overall composition is clamped at z_min and renormalised
    std::vector<value_t> Mw;     ///< [nc] kg/kmol
};

/// Add the rates of connection c, times dt, with their analytic derivatives, to the residual rhs and the Jacobian values
/// jac (blocks of n_vars x n_vars, row-major). The mass, volumetric and energy conversions use the upstream block:
/// its overall composition and Mw for z and mw, and the sum of its operators S_j D_j and S_j D_j H_j over the phases
/// with S_j > 0 for the total molar density and, unless f.h_is_state, the molar enthalpy, which is 0 for a zero
/// density. The energy row also carries the potential energy cell_spe[up] mw of the molar rate.
void dfm_add_ipr(const dfm_ipr& c, const dfm_ipr_fluid& f, const value_t* X, const value_t* vals, const value_t* ders,
                 const value_t* cell_spe, value_t dt, value_t* rhs, value_t* jac);

// Test entry points of darts.engines.dfm_closures. They are defined in dfm_well.cpp, the only TU that includes the
// kernel headers: a copy of their inline functions compiled in another TU, with other flags, could replace it at link.
/// phi = f Re and dphi/dRe of the friction law of P at n Reynolds numbers, each from a cold Colebrook start
void dfm_test_friction(const dfm_params& P, index_t n, const value_t* Re, value_t* phi, value_t* dphi);
/// u = f^-1/2 of the Colebrook-White Fanning factor at Re and relative roughness rr, from the start u
value_t dfm_test_colebrook_u(value_t Re, value_t rr, value_t u);
/// C0* and v_d* [m/s] of the current drift-flux closure of P at n faces q[6 i ...] = (G [kg/m2/s], ŝ_G, ŝ_L, rho_G,
/// rho_L, rho_M [kg/m3]) with the lagged sigma [N/m], mu_L [Pa s] and GEO_INCL of each face, and their partials over
/// (G, ŝ_G, ŝ_L, rho_G, rho_L) into dC0 and dvd [n][5]
void dfm_test_closure(const dfm_params& P, index_t n, const value_t* q, const value_t* sig, const value_t* mul,
                      const value_t* incl, value_t* C0, value_t* vd, value_t* dC0, value_t* dvd);
/// v_G, v_L [m/s] of the mobile-normalised split at the faces of dfm_test_closure and their partials over (G, ŝ_G,
/// ŝ_L, rho_G, rho_L) into dvG and dvL [n][5], with the current closures, or the lagged C00 and vD0 if C00 is not
/// null; C0 and vd: the liquid-weighted values the split used
void dfm_test_split(const dfm_params& P, index_t n, const value_t* q, const value_t* sig, const value_t* mul,
                    const value_t* incl, const value_t* C00, const value_t* vD0, value_t* vG, value_t* vL, value_t* C0,
                    value_t* vd, value_t* dvG, value_t* dvL);

#endif /* DFM_WELL_H */
