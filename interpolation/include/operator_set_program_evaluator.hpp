#ifndef OPERATOR_SET_PROGRAM_EVALUATOR_HPP
#define OPERATOR_SET_PROGRAM_EVALUATOR_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "evaluator_iface.h"
#include "op_program.hpp"

/**
 * @brief Engine-facing operator set that composes all engine operators of a cell, with their gradients, by running
 *        an operator program on the engine state and on the fields of a table evaluated at y = x[y_axes].
 *
 * Per batch of requested blocks:
 * 1. gather the table coordinates y of every requested block into a compact array (cell c = c-th requested block);
 * 2. evaluate the fields table (any operator_set_gradient_evaluator_iface with n_y dimensions and n_fields
 *    operators, typically an adaptive OBL interpolator) at those points, into scratch arrays indexed by c;
 * 3. run the program per cell and write every engine operator of block states_idxs[c]: the composed operators
 *    through the program's stores, the others as passthrough copies of table fields.
 *
 * The host entry runs the CPU executor (OpenMP over tiles of 16 cells); the device entry (GPU builds) runs a CUDA
 * kernel with one lane per gradient column, on the default stream. Both write only the rows of the requested blocks.
 * Batches larger than max_chunk_cells are processed in chunks, which bounds the scratch memory.
 *
 * Return codes: a negative code of the fields table is returned unchanged; -2 if any stored value or gradient entry
 * is not finite; 0 otherwise.
 *
 * Timers: with a timer node set by init_timer_node, the node measures the whole call and its sub-nodes "gather",
 * "fields" and "program" the three stages, all by the host clock. The device entry does not synchronise for them:
 * a device stage is attributed to the first later host wait (the table's own synchronisation, or the final status
 * read, which only the whole-call node includes).
 */
class operator_set_program_evaluator : public operator_set_gradient_evaluator_iface
{
public:
  static constexpr int default_max_chunk_cells = 1 << 18; ///< default upper bound on the cells per chunk

  /**
   * @brief Construct the operator set.
   *
   * @param fields  table of the fields: n_fields operators on the n_y table coordinates (not owned, must outlive
   *                this object). A host evaluator (operator_set_gradient_evaluator_cpu) gets its host-mirror
   *                shape set, so that it can also serve the device entry.
   * @param program the operator program (copied)
   * @throws std::invalid_argument if the table reports another operator count than n_fields, or, for a CPU
   *         interpolator, another dimension than n_y. The GPU interpolators report neither, so their layout is the
   *         caller's responsibility.
   */
  operator_set_program_evaluator(operator_set_gradient_evaluator_iface *fields, const op_program &program);
  ~operator_set_program_evaluator();

  operator_set_program_evaluator(const operator_set_program_evaluator &) = delete;
  operator_set_program_evaluator &operator=(const operator_set_program_evaluator &) = delete;

  /**
   * @brief Number of engine operators per block.
   */
  int get_n_ops() const override;

  /**
   * @brief Compute the operator values for one state (host).
   *
   * @param[in]  state  engine state, n_vars values
   * @param[out] values operator values, n_ops (resized if shorter)
   * @return 0, a negative code of the fields table, or -2 for a non-finite output
   */
  int evaluate(const std::vector<double> &state, std::vector<double> &values) override;

  /**
   * @brief Compute the operator values and gradients of the requested blocks (host).
   *
   * @param[in]  states        engine states, n_vars per block
   * @param[in]  states_idxs   blocks to evaluate
   * @param[out] values        operator values, n_ops per block (only the requested rows are written)
   * @param[out] derivatives   operator gradients, n_ops * n_vars per block (only the requested rows are written)
   * @return 0, a negative code of the fields table, or -2 for a non-finite output
   */
  int evaluate_with_derivatives(const std::vector<double> &states, const std::vector<int> &states_idxs,
                                std::vector<double> &values, std::vector<double> &derivatives) override;

#ifdef WITH_GPU
  /**
   * @brief Compute the operator values for one state on the device.
   *
   * @param[in]  state_d  engine state, n_vars values, device pointer
   * @param[out] values_d operator values, n_ops, device pointer
   * @return 0, a negative code of the fields table, or -2 for a non-finite output
   */
  int evaluate_d(double *state_d, double *values_d) override;

  /**
   * @brief Compute the operator values and gradients of the requested blocks on the device (default stream).
   *
   * @param[in]  n_states_idxs  number of requested blocks
   * @param[in]  state_d        engine states, n_vars per block, device pointer
   * @param[in]  states_idxs_d  blocks to evaluate, device pointer
   * @param[out] values_d       operator values, n_ops per block, device pointer (only the requested rows are written)
   * @param[out] derivatives_d  operator gradients, n_ops * n_vars per block, device pointer (requested rows only)
   * @return 0, a negative code of the fields table, or -2 for a non-finite output
   */
  int evaluate_with_derivatives_d(int n_states_idxs, double *state_d, int *states_idxs_d, double *values_d,
                                  double *derivatives_d) override;
#endif

  /**
   * @brief Axis statistics of the fields table for an engine state axis that is a table coordinate; the interface
   *        defaults for the other axes.
   */
  int get_axis_n_points(int axis) const override;
  double get_axis_min(int axis) const override;
  double get_axis_max(int axis) const override;

  /**
   * @brief Interpolation and supporting-point statistics of the fields table.
   */
  uint64_t get_n_interpolations() const override;
  uint64_t get_n_points_used() const override;
  uint64_t get_n_points_total() const override;

  const op_program &get_program() const { return program; }
  operator_set_gradient_evaluator_iface *get_fields() const { return fields; }

  /**
   * @brief Upper bound on the cells evaluated per chunk (scratch memory is proportional to it).
   */
  int get_max_chunk_cells() const { return max_chunk_cells; }
  void set_max_chunk_cells(int cells);

private:
  /**
   * @brief Table axis of an engine state axis, -1 if the state axis is not a table coordinate.
   */
  int table_axis(int axis) const;

  /**
   * @brief Throw std::out_of_range if a requested block lies outside the host arrays.
   */
  void check_host_arrays(const std::vector<double> &states, const std::vector<int> &states_idxs,
                         const std::vector<double> &values, const std::vector<double> &derivatives) const;

  /**
   * @brief Grow the host scratch to hold at least the given number of cells.
   */
  void reserve_host_scratch(size_t cells);

  operator_set_gradient_evaluator_iface *fields; ///< fields table (not owned)
  const op_program program;                      ///< the operator program
  int max_chunk_cells;                           ///< upper bound on the cells per chunk

  // host scratch, grow-only, sized for host_cells cells
  size_t host_cells = 0;
  std::vector<double> Y_h;  ///< table coordinates, n_y per cell
  std::vector<double> F_h;  ///< fields, n_fields per cell
  std::vector<double> dF_h; ///< field gradients, n_fields * n_y per cell
  std::vector<int> iota_h;  ///< 0, 1, ..., cells in the chunk - 1
  std::vector<int> single_idx;               ///< {0}, for evaluate()
  std::vector<double> single_derivatives;    ///< gradients discarded by evaluate()

#ifdef WITH_GPU
  /**
   * @brief Upload the program and choose the kernel launch configuration (first device call).
   */
  void prepare_device();

  /**
   * @brief Grow the device scratch to hold at least the given number of cells.
   */
  void reserve_device_scratch(size_t cells);

  /**
   * @brief Launch the program kernel for one chunk of nc cells on the default stream.
   */
  void launch_program_kernel(int nc, const int *idxs_d, const double *state_d, double *values_d,
                             double *derivatives_d);

  /**
   * @brief Release all device memory.
   */
  void free_device();

  // device copy of the program
  int *code_d = nullptr;        ///< 8 int per instruction: (op, d, a, b), (c, m, ma, mb)
  double *imm_d = nullptr;      ///< one immediate per instruction
  int *passthrough_d = nullptr; ///< (engine slot, field index) per entry
  int *ypos_d = nullptr;        ///< position of each state column in y_axes, or -1
  int *y_axes_d = nullptr;      ///< state columns of the table coordinates
  unsigned int *status_d = nullptr; ///< set when a stored output is not finite

  // launch configuration of the program kernel
  int lanes_per_cell = 0;       ///< power of two >= n_vars
  int cells_per_block = 0;
  size_t kernel_smem_bytes = 0; ///< dynamic shared memory per block

  // device scratch, grow-only, sized for device_cells cells
  size_t device_cells = 0;
  double *Y_d = nullptr;  ///< table coordinates, n_y per cell
  int *iota_d = nullptr;  ///< 0, 1, ..., cells in the chunk - 1, written by the gather kernel
  double *F_d = nullptr;  ///< fields, n_fields per cell
  double *dF_d = nullptr; ///< field gradients, n_fields * n_y per cell

  // evaluate_d
  int *single_idx_d = nullptr;           ///< {0}
  double *single_derivatives_d = nullptr; ///< gradients discarded by evaluate_d()
#endif
};

#endif /* OPERATOR_SET_PROGRAM_EVALUATOR_HPP */
