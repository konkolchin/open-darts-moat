#ifndef MS_WELL_H
#define MS_WELL_H

#include <vector>
#include <tuple>
#include <unordered_map>
#include <optional>

#include "globals.h"
#include "well_controls.h"
#include "evaluator_iface.h"

// Does not seem to be needed
// class csr_matrix_base;

struct segment
{
    double diameter = 0;
    double length = 0;
    double roughness = 0;
    //SegmentType type;
    double area = 0;
    double volume = 0;
    double diameter_annulus = 0;
    std::vector<std::tuple<index_t, index_t, value_t>> perforations;
};


/// Class for a multi-segment well
class ms_well
{
public:

    enum class WellType : int
    {
        PRODUCER = -1,
        INJECTOR = 1
    };

    enum class MS_Type : int
    {
        EPM,
        DFM
    };

    ms_well();

    void init_physics(int n_vars_, int n_ops_, std::vector<std::string> phase_names_,
        operator_set_gradient_evaluator_iface* well_ctrl_etor_, operator_set_gradient_evaluator_iface* thermal_var_etor_,
        int thermal_ = 0);

    void init_mech_physics(uint8_t N_VARS_, uint8_t P_VAR_, int n_vars_, int n_ops_, std::vector<std::string> phase_names_,
        operator_set_gradient_evaluator_iface* well_ctrl_etor_, operator_set_gradient_evaluator_iface* thermal_var_etor_,
        int thermal_ = 0);

    // the function changes (overwrites) jacobian equations for well_head_idx block
    // since well_head_idx has exactly 1 connection, it is assumed that
    // jac_well_head argument points to 2*n_vars*n_vars array of type value_t
    // first n_vars*n_vars correspond to diagonal block (well_head_idx>well_body_idx always)
    // second n_vars*n_vars correspond to offdiagonal
    // X and RHS vector are passed in full (yet)
    void set_bhp_control(bool is_inj, value_t target, std::vector<value_t>& inj_comp, value_t inj_temp)
    {
        this->control.set_bhp_control(is_inj, target, inj_comp, inj_temp);
    }
    void set_bhp_constraint(bool is_inj, value_t target, std::vector<value_t>& inj_comp, value_t inj_temp)
    {
        this->constraint.set_bhp_control(is_inj, target, inj_comp, inj_temp);
    }
    void set_rate_control(bool is_inj, well_control_iface::WellControlType control_type, index_t phase_idx,
        value_t target, std::vector<value_t>& inj_comp, value_t inj_temp)
    {
        this->control.set_rate_control(is_inj, control_type, phase_idx, target, inj_comp, inj_temp);
    }
    void set_rate_constraint(bool is_inj, well_control_iface::WellControlType control_type, index_t phase_idx,
        value_t target, std::vector<value_t>& inj_comp, value_t inj_temp)
    {
        this->constraint.set_rate_control(is_inj, control_type, phase_idx, target, inj_comp, inj_temp);
    }

    int initialize_control_epm(std::vector<value_t>& X);
    int initialize_control_dfm(std::vector<value_t>& X);

    int check_constraints(double dt, std::vector<value_t>& X);

    /// @brief Apply a changed EPM or DFM injection stream to the controlled wellhead in X and Xn:
    /// Apply the complete initialized pressure, composition, and thermal variable.
    /// Preserve physical well segment and reservoir states.
    /// @return True if the wellhead state was updated.
    bool update_injector_wellhead_composition(std::vector<value_t>& X, std::vector<value_t>& Xn);
    /// @brief Check constraints and keep the wellhead consistent with the active injection stream.
    /// Update X and Xn before checking constraints and again if the active stream changes.
    /// State updates are triggered by changes in prescribed injection composition.
    /// @return True if either state update changed the wellhead.
    bool check_constraints_and_update_wellhead_state(double dt, std::vector<value_t>& X, std::vector<value_t>& Xn);

    int add_to_jacobian(double dt, std::vector<value_t>& X, value_t* jac_well_head, std::vector<value_t>& RHS);

    int calc_rates(std::vector<value_t>& X, std::vector<value_t>& op_vals_arr, std::unordered_map<std::string, std::vector<value_t>>& time_data);

    int calc_rates_velocity(std::vector<value_t>& X, std::vector<value_t>& op_vals_arr, std::unordered_map<std::string, std::vector<value_t>>& time_data, index_t n_blocks);

    void addSegment();

    bool isProducer() const { return (well_type == WellType::PRODUCER); }

    int cross_flow(std::vector<value_t>& X);

    std::string name;
    MS_Type ms_type;
    WellType well_type; // type to be producer or injector
    // segment data type
    std::vector<segment> segments;

    int n_segments = -1;
    value_t segment_volume;
    value_t well_transmissibility;
    value_t well_head_depth;
    value_t well_body_depth;
    value_t segment_depth_increment;
    value_t segment_diameter;
    value_t segment_roughness;

    // Per-block depth and volume from the wellhead block (index 0) to the bottom block (index n_segments).
    // DFM wells: always given. EPM wells: empty (each body block takes the depth of the cell of its perforation and
    // segment_volume), or given by trajectory wells, whose blocks sit on the well path.
    std::vector<value_t> segment_volumes;
    std::vector<value_t> segment_depths;
    index_t num_segments;  // DFM wells: number of blocks, wellhead included
    // EPM wells with explicit block geometry: outlet block offset (from the wellhead) of body block s = 0..n_segments-1;
    // empty for a chain. outlets[0] = 0, so the wellhead keeps its single link; 1 <= outlets[s] <= s otherwise.
    std::vector<index_t> segment_outlets;
    // DFM wells: require each perforated segment within 1 mm of its cell depth. Trajectory wells place segment nodes
    // on the well path and carry the head across the perforation link instead, so they set it to false.
    bool check_perforation_depth = true;
    // The links of the well's blocks to cells take one head for all phases, from the cell's mixture density
    // sum_q S_q rho_q (ECLIPSE's head between a connection and its block), instead of the mean of the two blocks'
    // densities per phase; trajectory wells set it, whose blocks lie off their cells' depths. conn_mesh::add_wells
    // copies it into conn_mesh::mixture_head_block.
    bool mixture_head = false;

    // -1 until conn_mesh (add_wells, add_wells_mpfa) places the well, so that one not in the mesh is told apart
    index_t well_head_idx = -1;   // index of the wellhead segment, where well controls apply
    index_t well_body_idx = -1;   // index of the well segment right below the wellhead segment
    index_t well_bottom_idx = -1; // index of the well bottom segment
    index_t well_head_conn_idx;   // index of the connection between the two well segments at the top of the well (for EPM wells, connection is between the ghost segment and the lower segment)

    std::vector<std::tuple<index_t, index_t, value_t, value_t>> perforations;
    bool with_lateral_heat_transfer = false;   // only used for a DFM well. If true, lateral heat transfer between the DFM well segments and reservoir blocks is considered.
    std::vector<std::tuple<index_t, index_t, value_t>> connections_for_lateral_heat_transfer; // tuple of (dfm_segment_index, reservoir_block_index, geometric_part_of_the_heat_transfer_equation)

    well_control_iface control;
    well_control_iface constraint;

    std::vector<value_t> init_state;

    std::vector<value_t> phases_vels;        // phases velocities used for a DFM well
    std::vector<value_t> phases_vels_ders;   // phases velocities derivatives used for a DFM well

    std::vector<value_t> well_ctrl_ops;
    operator_set_evaluator_iface* well_ctrl_etor;
    operator_set_gradient_evaluator_iface* well_ctrl_etor_ad;  //adjoint method

    std::vector<value_t> state;
    std::vector<value_t> state_neighbour;
    std::vector<value_t> rates;
    // History values appended to the well state when the physics uses OBL history variables
    // (analogous to mesh->Xhistory_bounds for boundary cells). Empty unless history axes are active.
    std::vector<value_t> Xhistory_well_default;

    // n_block_size -- size of the full block, P_VAR -- index of the start of the state variables within block
    uint8_t n_block_size, P_VAR;
    int n_vars;
    int n_ops;
    int n_phases;
    std::vector<std::string> phase_names;
    int thermal;

private:
    // Store the injection composition last applied to the wellhead.
    // Compare against this value to update the wellhead only when the prescribed stream changes.
    std::optional<std::vector<value_t>> last_applied_injection_composition;
};

#endif /* MS_WELL_H */
