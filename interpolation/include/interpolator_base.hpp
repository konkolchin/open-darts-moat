#ifndef BB750132_A4A2_43EF_AB87_90364057EDC8
#define BB750132_A4A2_43EF_AB87_90364057EDC8

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>

#include "evaluator_iface.h"

/**
 * Interpolator base class
 */
class interpolator_base : public operator_set_gradient_evaluator_cpu
{
public:
    /**
     * @brief Construct an unbounded interpolator parametrized by (origin, step).
     *
     * The grid is defined entirely by a per-axis origin and cell size; it has no
     * upper bound. Adaptive interpolators use this form — cells are enumerated on
     * demand via signed multi-index keys (cell_key_t), so neither axes_max nor a
     * finite axes_points is needed, and the per-axis index may go below 0 or grow
     * arbitrarily large.
     *
     * @param[in] supporting_point_evaluator    Object used to compute operator values at supporting points
     * @param[in] axes_origin                   Grid origin (lower corner) for each axis
     * @param[in] axes_step                     Cell size for each axis
     */
    interpolator_base(operator_set_evaluator_iface *supporting_point_evaluator,
                      const std::vector<double> &axes_origin,
                      const std::vector<double> &axes_step);

    /**
     * @brief Construct a bounded interpolator with a finite dense grid.
     *
     * Used by static interpolators, whose dense vector storage requires a finite
     * number of supporting points per axis. axes_max is derived internally as
     * origin + (axes_points - 1) * step.
     *
     * @param[in] supporting_point_evaluator    Object used to compute operator values at supporting points
     * @param[in] axes_origin                   Grid origin (lower corner) for each axis
     * @param[in] axes_step                     Cell size for each axis
     * @param[in] axes_points                   Number of supporting points (minimum 2) along each axis
     */
    interpolator_base(operator_set_evaluator_iface *supporting_point_evaluator,
                      const std::vector<double> &axes_origin,
                      const std::vector<double> &axes_step,
                      const std::vector<int> &axes_points);

    /**
     * @brief Initialize interpolator, perform internal sanity checks unavailable at construction time
     *
     * @return int 0 if successful
     */
    virtual int init();

    /**
     * @brief Evaluate all operators at the given state (point in parametrization space)
     *        Runs timer and calls virtual interpolate routine
     *
     * @param[in]   state   Coordinates in parametrization space
     * @param[out]  values  Interpolated values
     * @return 0 if evaluation is successful
     */
    int evaluate(const std::vector<double> &state, std::vector<double> &values);

    /**
     * @brief Evaluate operators and their gradient for every specified state (point in parametrization space)
     *
     * @param[in]   states        Array of coordinates in parametrization space
     * @param[in]   states_idxs   Indexes of states in the input array which are marked for evaluation
     * @param[out]  values        Interpolated values
     * @param[out]  derivatives   Interpolation gradients
     * @return 0 if evaluation is successful
     */
    int evaluate_with_derivatives(const std::vector<double> &states, const std::vector<int> &states_idxs,
                                  std::vector<double> &values, std::vector<double> &derivatives);

    /**
     * @brief Compute interpolation for all operators at the given point
     *
     * @param[in]   point   Coordinates in parametrization space
     * @param[out]  values  Interpolated values
     * @return 0 if interpolation is successful
     */
    virtual int interpolate(const std::vector<double> &point, std::vector<double> &values) = 0;

    /**
     * @brief Compute interpolation and its gradient for all operators at every specified point
     *
     * @param[in]   points        Array of coordinates in parametrization space
     * @param[in]   points_idxs   Indexes of points in the points array which are marked for interpolation
     * @param[out]  values        Interpolated values
     * @param[out]  derivatives   Interpolation gradients
     * @return 0 if interpolation is successful
     */
    virtual int interpolate_with_derivatives(const std::vector<double> &points, const std::vector<int> &points_idxs,
                                             std::vector<double> &values, std::vector<double> &derivatives) = 0;

     /**
      * @brief Write interpolator data to file
      *
      * @param filename name of the file
      * @return int error code
      */
    virtual int write_to_file(const std::string & /*filename*/)
    {
        printf ("Not implemented!\n");
        return -1;
    };

    /**
     * @brief Get the number of dimensions in interpolation space
     *        Virtual, to be overriden by a child class
     *
     */
    virtual int get_n_dims() const = 0;

    /**
     * @brief Get the number of operators
     *        Virtual, to be overriden by a child class
     *
     */
    virtual int get_n_ops() const = 0;

    /**
     * @brief Get the number of supporting points for the given axis
     *
     * @param axis index of axis in question
     */
    int get_axis_n_points(int axis) const;

    /**
     * @brief Get the parametrization minimum value for given axis
     *
     * @param axis index of axis in question
     */
    double get_axis_min(int axis) const;

    /**
     * @brief Get the parametrization maximum value for given axis
     *
     * @param axis index of axis in question
     */
    double get_axis_max(int axis) const;

    /**
     * @brief Get the number of interpolations that took place
     *
     */
    uint64_t get_n_interpolations() const;

    /**
     * @brief Get the total number of supporting points in parameter space
     *
     * @return the total number of supporting points
     */
    uint64_t get_n_points_total() const;

    /**
     * @brief Get the number of supporting points used (evaluated through supporting_point_evaluator)
     *        The number is equal to n_points_total for static interpolation methods
     *
     * @return the number of supporting points used
     */
    uint64_t get_n_points_used() const;

protected:
    const std::vector<double> axes_origin;                    ///< grid origin (lower corner) at each axis
    const std::vector<double> axes_step;                      ///< the distance between neighbor supporting points for each axis
    const std::vector<int> axes_points;                       ///< number of supporting points along each axis (empty for unbounded/adaptive grids)
    const std::vector<double> axes_max;                       ///< maximum of each axis (empty for unbounded/adaptive grids; bounded grids only)
    operator_set_evaluator_iface *supporting_point_evaluator; ///< object which computes operator values for supporting points

    std::vector<double> axes_step_inv; ///< inverse of step (to avoid division)

    uint64_t n_interpolations; ///< Number of interpolations that took place
    uint64_t n_points_total;   ///< Total number of parametrization points (advisory; may saturate for huge grids — n_points_total_fp is authoritative)
    double n_points_total_fp;  ///< Total number of parametrization points in floating point format, used for diagnostics and overflow detection
    uint64_t n_points_used;    ///< Number of parametrization points which were used (equal to n_points_total for static interpolators)

    std::vector<double> new_point_coords;    ///< intermediate storage for supporting point generation
    std::vector<double> new_operator_values; ///< intermediate storage for supporting point generation

private:
    int n_dims; ///< number of dimensions in parameter space
    int n_ops;  ///< number of oparators to be interpolated for every
};

// Out-of-class definitions (header-only)

namespace interpolator_base_detail
{
// Derive the per-axis upper bound of a finite dense grid from (origin, step, points).
// Only used by the bounded (static) ctor; unbounded grids leave axes_max empty.
inline std::vector<double> make_axes_max(const std::vector<double> &origin,
                                  const std::vector<double> &step,
                                  const std::vector<int> &points)
{
    std::vector<double> mx(origin.size());
    for (std::size_t d = 0; d < origin.size(); ++d)
        mx[d] = origin[d] + (points[d] - 1) * step[d];
    return mx;
}
} // namespace interpolator_base_detail

inline interpolator_base::interpolator_base(operator_set_evaluator_iface *supporting_point_evaluator_,
                                     const std::vector<double> &axes_origin_,
                                     const std::vector<double> &axes_step_)
    : axes_origin(axes_origin_),
      axes_step(axes_step_),
      axes_points(),
      axes_max(),
      supporting_point_evaluator(supporting_point_evaluator_)
{
    n_dims = static_cast<int>(axes_origin_.size());
    assert(axes_step_.size() == axes_origin_.size());
    axes_step_inv.resize(n_dims);
    for (int dim = 0; dim < n_dims; dim++)
        axes_step_inv[dim] = 1.0 / axes_step_[dim];

    // Unbounded grid: there is no finite supporting-point count. n_points_total is a
    // diagnostic only (the "% generated" OBL stat); leave it 0 so callers can detect
    // the unbounded case. Adaptive storage keys on cell_key_t and never forms a flat
    // mixed-radix product, so the old 1024^n_dims overflow cannot occur here.
    n_points_total_fp = 0.0;
    n_points_total = 0;
    n_points_used = 0;
    n_interpolations = 0;
}

inline interpolator_base::interpolator_base(operator_set_evaluator_iface *supporting_point_evaluator_,
                                     const std::vector<double> &axes_origin_,
                                     const std::vector<double> &axes_step_,
                                     const std::vector<int> &axes_points_)
    : axes_origin(axes_origin_),
      axes_step(axes_step_),
      axes_points(axes_points_),
      axes_max(interpolator_base_detail::make_axes_max(axes_origin_, axes_step_, axes_points_)),
      supporting_point_evaluator(supporting_point_evaluator_)
{
    n_dims = static_cast<int>(axes_origin_.size());
    assert(axes_step_.size() == axes_origin_.size());
    assert(axes_points_.size() == axes_origin_.size());
    axes_step_inv.resize(n_dims);
    for (int dim = 0; dim < n_dims; dim++)
        axes_step_inv[dim] = 1.0 / axes_step_[dim];

    // Bounded dense grid: n_points_total is the real product (overflow-safe in fp,
    // saturated in uint64_t). The static init() validates it against index_t range
    // before allocating dense storage.
    n_points_total_fp = 1.0;
    for (int dim = 0; dim < n_dims; dim++)
        n_points_total_fp *= static_cast<double>(axes_points_[dim]);

    if (n_points_total_fp > static_cast<double>(std::numeric_limits<uint64_t>::max()))
        n_points_total = std::numeric_limits<uint64_t>::max();
    else
        n_points_total = static_cast<uint64_t>(n_points_total_fp);

    n_points_used = 0;
    n_interpolations = 0;
}

inline int interpolator_base::init()
{
    // take n_dims from derived interpolator class
    int n_dims_interpolator = this->get_n_dims();
    // take n_dims from parameter space passed during cunstruction
    // make sure they match
    assert(n_dims_interpolator == n_dims);
    n_ops = this->get_n_ops();

    new_point_coords.resize(n_dims_interpolator);
    new_operator_values.resize(n_ops);

    return 0;
}

inline int interpolator_base::evaluate(const std::vector<value_t> &state, std::vector<value_t> &values)
{
    if (timer) timer->start();
    // call implementation of a derived class
    this->interpolate(state, values);
    if (timer) timer->stop();
    n_interpolations += n_ops;
    return 0;
}

inline int interpolator_base::evaluate_with_derivatives(const std::vector<double> &states,
                                                 const std::vector<int> &states_idxs,
                                                 std::vector<double> &values,
                                                 std::vector<double> &derivatives)
{
    // check consistency of input arrays
    assert(n_dims * values.size() == derivatives.size());
    if (!states_idxs.empty())
    {
        assert(states.size() > static_cast<size_t>(*std::max_element(states_idxs.begin(), states_idxs.end()) * n_dims));
    }

    if (timer) timer->start();
    // call implementation of a derived class
    this->interpolate_with_derivatives(states, states_idxs, values, derivatives);
    if (timer) timer->stop();
    n_interpolations += states_idxs.size() * n_ops;
    return 0;
}

inline int interpolator_base::get_axis_n_points(int axis) const
{
    // Unbounded grids have no finite point count; report 0 (the OBL-stats print
    // guards against this). Bounded grids return the real per-axis count.
    return axes_points.empty() ? 0 : axes_points[axis];
}

inline double interpolator_base::get_axis_max(int axis) const
{
    // Unbounded grids have no upper bound; report +inf so any engine-side axis clamp
    // (e.g. the engine_super_cpu temperature clamp) becomes a no-op on the upper side
    // — consistent with the adaptive cache being free to extrapolate past the window.
    return axes_max.empty() ? std::numeric_limits<double>::max() : axes_max[axis];
}

inline double interpolator_base::get_axis_min(int axis) const
{
    return axes_origin[axis];
}

inline uint64_t interpolator_base::get_n_interpolations() const
{
    return n_interpolations;
}

inline uint64_t interpolator_base::get_n_points_total() const
{
    return n_points_total;
}

inline uint64_t interpolator_base::get_n_points_used() const
{
    return n_points_used;
}

#endif /* BB750132_A4A2_43EF_AB87_90364057EDC8 */
