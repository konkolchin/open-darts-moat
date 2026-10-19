#ifndef OP_PROGRAM_HPP
#define OP_PROGRAM_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @brief Opcodes of an operator program. The values are part of the encoding shared with
 *        darts.physics.base.op_program.
 *
 * Every instruction except store computes a forward-mode dual number, a value and its gradient with respect to the
 * n_vars engine state variables, into a register. The arithmetic replays darts.physics.base.dual.Dual operation by
 * operation.
 */
enum class op_program_opcode : int
{
  state = 0,    ///< x[c], gradient e_c
  field = 1,    ///< F[c], gradient dF[c][j] in column y_axes[j]
  constant = 2, ///< imm, zero gradient
  add = 3,      ///< a + b, gradient da + db
  sub = 4,      ///< a - b, gradient da - db
  mul = 5,      ///< a * b, gradient da * b + db * a
  div = 6,      ///< a * inv with inv = 1 / b, gradient da * inv - db * (a * inv * inv)
  neg = 7,      ///< -a, gradient -da
  powc = 8,     ///< pow(a, imm), gradient da * (imm * pow(a, imm - 1))
  exp = 9,      ///< v = exp(a), gradient da * v
  log = 10,     ///< log(a), gradient da * (1 / a)
  sqrt = 11,    ///< v = sqrt(a), gradient da * (0.5 / v)
  le = 12,      ///< a <= b ? 1 : 0, zero gradient
  ge = 13,      ///< a >= b ? 1 : 0, zero gradient
  select = 14,  ///< register c != 0 ? a : b, value and gradient
  store = 15    ///< engine operator slot d <- register a
};

/**
 * @brief One decoded instruction of an operator program.
 */
struct op_program_instruction
{
  op_program_opcode op; ///< opcode
  int d;                ///< destination register; engine operator slot for a store
  int a;                ///< first operand register, -1 if unused
  int b;                ///< second operand register, -1 if unused
  int c;                ///< state index (state), field index (field), predicate register (select), -1 otherwise
  uint32_t m;           ///< gradient columns of the result that may be non-zero; of the stored register for a store
  uint32_t ma;          ///< gradient mask of the value held by register a at this instruction, 0 if a is unused
  uint32_t mb;          ///< gradient mask of the value held by register b at this instruction, 0 if b is unused
  double imm;           ///< value (constant) or exponent (powc), 0 otherwise
};

/**
 * @brief Straight-line operator program: composes all engine operators of a cell, with their gradients, from the
 *        engine state x and from the fields F(y) of a table evaluated at y = x[y_axes].
 *
 * Encoding (shared with darts.physics.base.op_program.OpProgram):
 * - code: 6 int32 per instruction, row-major (op, d, a, b, c, mask). d is the destination register (engine operator
 *   slot for a store); a and b are operand registers or -1; c is the state index (state), the field index (field),
 *   the predicate register (select), -1 otherwise; mask is the bitmask of the gradient columns that are structurally
 *   non-zero in the result (for a store: in the stored register).
 * - imm: one double per instruction, the value of a constant or the exponent of a powc, 0 otherwise.
 * - passthrough: 2 int32 per entry (engine slot, field index): the slot takes the field value and its gradient
 *   dF/dy in the columns y_axes, exact zeros elsewhere.
 * - y_axes: the state columns that form the table coordinates y.
 *
 * Every engine operator slot is written exactly once per cell, by a store or by a passthrough entry. A register may
 * be the destination of an instruction that reads it: executors read all operands before writing the destination.
 * An executor reads an operand gradient column only inside the operand mask (outside it the column is an exact
 * zero) and stores exact zeros outside the mask of the stored register.
 *
 * The constructor validates the encoding (bounds, n_vars <= 32, defined operands, masks, slot coverage) and throws
 * std::invalid_argument on a violation, then decodes it: operand masks are resolved per instruction and the
 * position of every state column in y_axes is tabulated.
 */
class op_program
{
public:
  static constexpr int max_vars = 32;    ///< gradient masks are 32-bit
  static constexpr int max_regs = 65536; ///< upper bound on the register file size
  static constexpr int n_opcodes = 16;   ///< number of opcodes
  static constexpr int code_width = 6;   ///< int32 entries per instruction in the encoding

  /**
   * @brief Validate and decode an encoded program.
   *
   * @param code        6 int32 per instruction (op, d, a, b, c, mask), row-major
   * @param imm         one immediate per instruction
   * @param passthrough 2 int32 per entry (engine slot, field index), row-major
   * @param y_axes      state columns of the table coordinates
   * @param n_regs      number of registers
   * @param n_vars      number of engine state variables (gradient columns), at most 32
   * @param n_ops       number of engine operators per cell
   * @param n_fields    number of fields per table point (stride of the fields arrays)
   */
  op_program(const std::vector<int> &code, const std::vector<double> &imm, const std::vector<int> &passthrough,
             const std::vector<int> &y_axes, int n_regs, int n_vars, int n_ops, int n_fields);

  /**
   * @brief Check the encoding; throws std::invalid_argument naming the first violation.
   */
  void validate() const;

  /**
   * @brief Name of an opcode as used by the Python disassembler, "?" if out of range.
   */
  static const char *opcode_name(int op);

  int get_n_regs() const { return n_regs; }
  int get_n_vars() const { return n_vars; }
  int get_n_ops() const { return n_ops; }
  int get_n_fields() const { return n_fields; }
  int get_n_y() const { return static_cast<int>(y_axes.size()); }
  int get_n_instructions() const { return static_cast<int>(instructions.size()); }
  int get_n_passthrough() const { return static_cast<int>(passthrough.size() / 2); }

  const std::vector<op_program_instruction> &get_instructions() const { return instructions; }
  const std::vector<int> &get_passthrough() const { return passthrough; } ///< (engine slot, field index) pairs
  const std::vector<int> &get_y_axes() const { return y_axes; }
  const std::vector<int> &get_ypos() const { return ypos; } ///< position of each state column in y_axes, or -1
  const std::vector<int> &get_code() const { return code; }
  const std::vector<double> &get_imm() const { return imm; }

private:
  void decode();

  std::vector<int> code;
  std::vector<double> imm;
  std::vector<int> passthrough;
  std::vector<int> y_axes;
  int n_regs;
  int n_vars;
  int n_ops;
  int n_fields;

  std::vector<op_program_instruction> instructions;
  std::vector<int> ypos;
};

inline op_program::op_program(const std::vector<int> &code_, const std::vector<double> &imm_,
                              const std::vector<int> &passthrough_, const std::vector<int> &y_axes_, int n_regs_,
                              int n_vars_, int n_ops_, int n_fields_)
    : code(code_), imm(imm_), passthrough(passthrough_), y_axes(y_axes_), n_regs(n_regs_), n_vars(n_vars_),
      n_ops(n_ops_), n_fields(n_fields_)
{
  validate();
  decode();
}

inline const char *op_program::opcode_name(int op)
{
  static const char *const names[n_opcodes] = {"state", "field", "const", "add", "sub", "mul", "div", "neg",
                                               "powc", "exp", "log", "sqrt", "le", "ge", "select", "store"};
  return op >= 0 && op < n_opcodes ? names[op] : "?";
}

namespace op_program_detail
{
/**
 * @brief Gradient columns of a mask as text, e.g. "{0, 4, 5}".
 */
inline std::string mask_columns(uint32_t mask)
{
  std::string s = "{";
  for (int k = 0; k < op_program::max_vars; ++k)
    if ((mask >> k) & 1u)
      s += (s.size() > 1 ? ", " : "") + std::to_string(k);
  return s + "}";
}
} // namespace op_program_detail

inline void op_program::validate() const
{
  using opc = op_program_opcode;
  auto fail = [](const std::string &what) { throw std::invalid_argument("op_program: " + what); };

  if (n_vars < 1 || n_vars > max_vars)
    fail("n_vars = " + std::to_string(n_vars) + " is outside [1, " + std::to_string(max_vars) + "]");
  if (n_ops < 1)
    fail("n_ops = " + std::to_string(n_ops) + " must be positive");
  if (n_fields < 1)
    fail("n_fields = " + std::to_string(n_fields) + " must be positive");
  if (n_regs < 0 || n_regs > max_regs)
    fail("n_regs = " + std::to_string(n_regs) + " is outside [0, " + std::to_string(max_regs) + "]");
  if (code.size() % code_width != 0)
    fail("code holds " + std::to_string(code.size()) + " entries, not a multiple of " + std::to_string(code_width));
  const size_t n_ins = code.size() / code_width;
  if (imm.size() != n_ins)
    fail("imm holds " + std::to_string(imm.size()) + " entries for " + std::to_string(n_ins) + " instructions");
  if (passthrough.size() % 2 != 0)
    fail("passthrough holds an odd number of entries (" + std::to_string(passthrough.size()) + ")");
  if (y_axes.empty())
    fail("y_axes is empty");

  uint32_t y_mask = 0;
  for (size_t j = 0; j < y_axes.size(); ++j)
  {
    const int y = y_axes[j];
    if (y < 0 || y >= n_vars)
      fail("y_axes[" + std::to_string(j) + "] = " + std::to_string(y) + " is not a state column");
    if ((y_mask >> y) & 1u)
      fail("y_axes lists state column " + std::to_string(y) + " twice");
    y_mask |= 1u << y;
  }

  std::vector<char> covered(static_cast<size_t>(n_ops), 0);
  std::vector<char> defined(static_cast<size_t>(n_regs), 0);
  std::vector<uint32_t> reg_mask(static_cast<size_t>(n_regs), 0u);
  for (size_t i = 0; i < n_ins; ++i)
  {
    const int *w = code.data() + i * code_width;
    const int op = w[0], d = w[1], a = w[2], b = w[3], c = w[4];
    const uint32_t m = static_cast<uint32_t>(w[5]);
    if (op < 0 || op >= n_opcodes)
      fail("instruction " + std::to_string(i) + ": unknown opcode " + std::to_string(op));
    const std::string here = "instruction " + std::to_string(i) + " (" + opcode_name(op) + ")";
    auto need_register = [&](int r, const char *role) {
      if (r < 0 || r >= n_regs || !defined[r])
        fail(here + ": " + role + " register " + std::to_string(r) + " is out of range or not yet written");
    };
    auto need_unused = [&](int v, const char *role) {
      if (v != -1)
        fail(here + ": " + role + " must be -1, got " + std::to_string(v));
    };

    uint32_t expected = 0;
    switch (static_cast<opc>(op))
    {
    case opc::state:
      need_unused(a, "operand a");
      need_unused(b, "operand b");
      if (c < 0 || c >= n_vars)
        fail(here + ": state index " + std::to_string(c) + " is outside [0, " + std::to_string(n_vars) + ")");
      expected = 1u << c;
      break;
    case opc::field:
      need_unused(a, "operand a");
      need_unused(b, "operand b");
      if (c < 0 || c >= n_fields)
        fail(here + ": field index " + std::to_string(c) + " is outside [0, " + std::to_string(n_fields) + ")");
      expected = y_mask;
      break;
    case opc::constant:
      need_unused(a, "operand a");
      need_unused(b, "operand b");
      need_unused(c, "field c");
      break;
    case opc::add:
    case opc::sub:
    case opc::mul:
    case opc::div:
      need_register(a, "operand a");
      need_register(b, "operand b");
      need_unused(c, "field c");
      expected = reg_mask[a] | reg_mask[b];
      break;
    case opc::le:
    case opc::ge:
      need_register(a, "operand a");
      need_register(b, "operand b");
      need_unused(c, "field c");
      break;
    case opc::neg:
    case opc::powc:
    case opc::exp:
    case opc::log:
    case opc::sqrt:
      need_register(a, "operand a");
      need_unused(b, "operand b");
      need_unused(c, "field c");
      expected = reg_mask[a];
      break;
    case opc::select:
      need_register(a, "operand a");
      need_register(b, "operand b");
      need_register(c, "predicate");
      expected = reg_mask[a] | reg_mask[b];
      break;
    case opc::store:
      need_register(a, "stored");
      need_unused(b, "operand b");
      need_unused(c, "field c");
      if (d < 0 || d >= n_ops)
        fail(here + ": operator slot " + std::to_string(d) + " is outside [0, " + std::to_string(n_ops) + ")");
      if (covered[d])
        fail(here + ": operator slot " + std::to_string(d) + " is written twice");
      covered[d] = 1;
      expected = reg_mask[a];
      break;
    }
    if (m != expected)
      fail(here + ": gradient mask " + op_program_detail::mask_columns(m) + " differs from " +
           op_program_detail::mask_columns(expected) + ", the mask implied by its operands");
    if (static_cast<opc>(op) != opc::store)
    {
      if (d < 0 || d >= n_regs)
        fail(here + ": destination register " + std::to_string(d) + " is outside [0, " + std::to_string(n_regs) +
             ")");
      defined[d] = 1;
      reg_mask[d] = m;
    }
  }

  for (size_t q = 0; q < passthrough.size() / 2; ++q)
  {
    const int slot = passthrough[2 * q], j = passthrough[2 * q + 1];
    const std::string here = "passthrough entry " + std::to_string(q);
    if (slot < 0 || slot >= n_ops)
      fail(here + ": operator slot " + std::to_string(slot) + " is outside [0, " + std::to_string(n_ops) + ")");
    if (j < 0 || j >= n_fields)
      fail(here + ": field index " + std::to_string(j) + " is outside [0, " + std::to_string(n_fields) + ")");
    if (covered[slot])
      fail(here + ": operator slot " + std::to_string(slot) + " is written twice");
    covered[slot] = 1;
  }
  for (int s = 0; s < n_ops; ++s)
    if (!covered[s])
      fail("operator slot " + std::to_string(s) + " is written neither by a store nor by a passthrough entry");
}

inline void op_program::decode()
{
  const size_t n_ins = code.size() / code_width;
  instructions.resize(n_ins);
  std::vector<uint32_t> reg_mask(static_cast<size_t>(n_regs), 0u);
  for (size_t i = 0; i < n_ins; ++i)
  {
    const int *w = code.data() + i * code_width;
    op_program_instruction &ins = instructions[i];
    ins.op = static_cast<op_program_opcode>(w[0]);
    ins.d = w[1];
    ins.a = w[2];
    ins.b = w[3];
    ins.c = w[4];
    ins.m = static_cast<uint32_t>(w[5]);
    ins.imm = imm[i];
    ins.ma = ins.a >= 0 ? reg_mask[ins.a] : 0u;
    ins.mb = ins.b >= 0 ? reg_mask[ins.b] : 0u;
    if (ins.op != op_program_opcode::store)
      reg_mask[ins.d] = ins.m;
  }
  ypos.assign(static_cast<size_t>(n_vars), -1);
  for (size_t j = 0; j < y_axes.size(); ++j)
    ypos[y_axes[j]] = static_cast<int>(j);
}

// ─── CPU executor ──────────────────────────────────────────────────────────────

/// Cells per tile of the CPU executor.
inline constexpr int op_program_cpu_tile = 16;

/// Smallest batch for which the CPU executor opens an OpenMP parallel region.
inline constexpr int op_program_omp_min_batch = 64;

#if defined(_OPENMP) && _OPENMP >= 201307
#define OP_PROGRAM_OMP_SIMD 1
#else
#define OP_PROGRAM_OMP_SIMD 0
#endif

namespace op_program_detail
{
/**
 * @brief Run a program on one tile of up to B cells.
 *
 * The register file is a structure of arrays with the cell innermost: register r holds its values at rv[r*B + c]
 * and its gradient column k at rd[(r*n_vars + k)*B + c]. Gradient loops visit only the columns in the result mask
 * and read an operand column only inside the operand mask. A tail tile (nb < B) computes its unused lanes on a copy
 * of the last cell and stores only the nb valid cells.
 *
 * @param[in]  P    program
 * @param[in]  nb   number of valid cells in the tile, 1..B
 * @param[in]  idxs engine block of every cell of the tile
 * @param[in]  X    engine states, n_vars per block
 * @param[in]  F    fields of the tile's cells, n_fields per cell
 * @param[in]  dF   field gradients dF/dy of the tile's cells, n_fields * n_y per cell
 * @param[out] V    engine operator values, n_ops per block (written at the tile's blocks)
 * @param[out] D    engine operator gradients, n_ops * n_vars per block (written at the tile's blocks)
 * @param      rv   register values, n_regs * B
 * @param      rd   register gradients, n_regs * n_vars * B
 * @return number of non-finite values and gradient entries stored
 */
template <int B>
inline long long run_tile(const op_program &P, const int nb, const int *idxs, const double *X, const double *F,
                          const double *dF, double *V, double *D, double *rv, double *rd)
{
  using opc = op_program_opcode;
  const size_t nv = static_cast<size_t>(P.get_n_vars());
  const size_t ny = static_cast<size_t>(P.get_n_y());
  const size_t nf = static_cast<size_t>(P.get_n_fields());
  const size_t n_ops = static_cast<size_t>(P.get_n_ops());
  const int *ypos = P.get_ypos().data();
  const int *y_axes = P.get_y_axes().data();
  const int *pt = P.get_passthrough().data();
  const int n_pt = P.get_n_passthrough();

  alignas(64) const double zero[B] = {};
  alignas(64) double t0[B], t1[B], inv[B], w[B];
  size_t pos[B], blk[B]; // tile lane -> cell of the tile (tail lanes repeat the last cell), engine block
  for (int c = 0; c < B; ++c)
  {
    pos[c] = static_cast<size_t>(c < nb ? c : nb - 1);
    blk[c] = static_cast<size_t>(idxs[pos[c]]);
  }
  auto reg_val = [rv](int r) { return rv + static_cast<size_t>(r) * B; };
  auto reg_col = [rd, nv](int r, size_t k) { return rd + (static_cast<size_t>(r) * nv + k) * B; };
  long long n_bad = 0;

  // passthrough rows: table value, interpolant gradient in the y columns, exact zeros elsewhere
  for (int c = 0; c < nb; ++c)
  {
    const double *Fc = F + static_cast<size_t>(c) * nf;
    const double *dFc = dF + static_cast<size_t>(c) * nf * ny;
    double *Vc = V + blk[c] * n_ops;
    double *Dc = D + blk[c] * n_ops * nv;
    for (int q = 0; q < n_pt; ++q)
    {
      const size_t slot = static_cast<size_t>(pt[2 * q]);
      const size_t j = static_cast<size_t>(pt[2 * q + 1]);
      const double v = Fc[j];
      Vc[slot] = v;
      n_bad += !std::isfinite(v);
      const double *src = dFc + j * ny;
      double *dst = Dc + slot * nv;
      for (size_t k = 0; k < nv; ++k)
      {
        const double dv = ypos[k] >= 0 ? src[ypos[k]] : 0.0;
        dst[k] = dv;
        n_bad += !std::isfinite(dv);
      }
    }
  }

  for (const op_program_instruction &I : P.get_instructions())
  {
    switch (I.op)
    {
    case opc::state:
    {
      double *vd = reg_val(I.d);
      double *dd = reg_col(I.d, static_cast<size_t>(I.c));
      for (int c = 0; c < B; ++c)
        vd[c] = X[blk[c] * nv + static_cast<size_t>(I.c)];
      for (int c = 0; c < B; ++c)
        dd[c] = 1.0;
      break;
    }
    case opc::field:
    {
      double *vd = reg_val(I.d);
      const size_t fc = static_cast<size_t>(I.c);
      for (int c = 0; c < B; ++c)
        vd[c] = F[pos[c] * nf + fc];
      for (size_t j = 0; j < ny; ++j)
      {
        double *col = reg_col(I.d, static_cast<size_t>(y_axes[j]));
        for (int c = 0; c < B; ++c)
          col[c] = dF[(pos[c] * nf + fc) * ny + j];
      }
      break;
    }
    case opc::constant:
    {
      double *vd = reg_val(I.d);
      for (int c = 0; c < B; ++c)
        vd[c] = I.imm;
      break;
    }
    case opc::add:
    case opc::sub:
    {
      const double *va = reg_val(I.a), *vb = reg_val(I.b);
      double *vd = reg_val(I.d);
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = ((I.ma >> k) & 1u) ? reg_col(I.a, k) : zero;
        const double *db = ((I.mb >> k) & 1u) ? reg_col(I.b, k) : zero;
        double *o = reg_col(I.d, k);
        if (I.op == opc::add)
        {
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
          for (int c = 0; c < B; ++c)
            o[c] = da[c] + db[c];
        }
        else
        {
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
          for (int c = 0; c < B; ++c)
            o[c] = da[c] - db[c];
        }
      }
      if (I.op == opc::add)
      {
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          vd[c] = va[c] + vb[c];
      }
      else
      {
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          vd[c] = va[c] - vb[c];
      }
      break;
    }
    case opc::mul:
    {
      const double *va = reg_val(I.a), *vb = reg_val(I.b);
      double *vd = reg_val(I.d);
      for (int c = 0; c < B; ++c)
      {
        t0[c] = va[c];
        t1[c] = vb[c];
      }
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = ((I.ma >> k) & 1u) ? reg_col(I.a, k) : zero;
        const double *db = ((I.mb >> k) & 1u) ? reg_col(I.b, k) : zero;
        double *o = reg_col(I.d, k);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          o[c] = da[c] * t1[c] + db[c] * t0[c];
      }
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
      for (int c = 0; c < B; ++c)
        vd[c] = t0[c] * t1[c];
      break;
    }
    case opc::div:
    {
      const double *va = reg_val(I.a), *vb = reg_val(I.b);
      double *vd = reg_val(I.d);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
      for (int c = 0; c < B; ++c)
      {
        inv[c] = 1.0 / vb[c];
        t0[c] = va[c];
        w[c] = t0[c] * inv[c] * inv[c];
      }
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = ((I.ma >> k) & 1u) ? reg_col(I.a, k) : zero;
        const double *db = ((I.mb >> k) & 1u) ? reg_col(I.b, k) : zero;
        double *o = reg_col(I.d, k);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          o[c] = da[c] * inv[c] - db[c] * w[c];
      }
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
      for (int c = 0; c < B; ++c)
        vd[c] = t0[c] * inv[c];
      break;
    }
    case opc::neg:
    {
      const double *va = reg_val(I.a);
      double *vd = reg_val(I.d);
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = reg_col(I.a, k);
        double *o = reg_col(I.d, k);
        for (int c = 0; c < B; ++c)
          o[c] = -da[c];
      }
      for (int c = 0; c < B; ++c)
        vd[c] = -va[c];
      break;
    }
    case opc::powc:
    {
      const double *va = reg_val(I.a);
      double *vd = reg_val(I.d);
      for (int c = 0; c < B; ++c)
      {
        t0[c] = va[c];
        t1[c] = I.imm * std::pow(t0[c], I.imm - 1.0);
      }
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = reg_col(I.a, k);
        double *o = reg_col(I.d, k);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          o[c] = da[c] * t1[c];
      }
      for (int c = 0; c < B; ++c)
        vd[c] = std::pow(t0[c], I.imm);
      break;
    }
    case opc::exp:
    case opc::log:
    case opc::sqrt:
    {
      const double *va = reg_val(I.a);
      double *vd = reg_val(I.d);
      for (int c = 0; c < B; ++c)
      {
        t0[c] = va[c];
        if (I.op == opc::exp)
        {
          vd[c] = std::exp(t0[c]);
          t1[c] = vd[c];
        }
        else if (I.op == opc::log)
        {
          t1[c] = 1.0 / t0[c];
          vd[c] = std::log(t0[c]);
        }
        else
        {
          vd[c] = std::sqrt(t0[c]);
          t1[c] = 0.5 / vd[c];
        }
      }
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = reg_col(I.a, k);
        double *o = reg_col(I.d, k);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          o[c] = da[c] * t1[c];
      }
      break;
    }
    case opc::le:
    {
      const double *va = reg_val(I.a), *vb = reg_val(I.b);
      double *vd = reg_val(I.d);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
      for (int c = 0; c < B; ++c)
        vd[c] = va[c] <= vb[c] ? 1.0 : 0.0;
      break;
    }
    case opc::ge:
    {
      const double *va = reg_val(I.a), *vb = reg_val(I.b);
      double *vd = reg_val(I.d);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
      for (int c = 0; c < B; ++c)
        vd[c] = va[c] >= vb[c] ? 1.0 : 0.0;
      break;
    }
    case opc::select:
    {
      // gradients first: the destination may be the predicate register
      const double *va = reg_val(I.a), *vb = reg_val(I.b), *pr = reg_val(I.c);
      double *vd = reg_val(I.d);
      for (size_t k = 0; k < nv; ++k)
      {
        if (!((I.m >> k) & 1u))
          continue;
        const double *da = ((I.ma >> k) & 1u) ? reg_col(I.a, k) : zero;
        const double *db = ((I.mb >> k) & 1u) ? reg_col(I.b, k) : zero;
        double *o = reg_col(I.d, k);
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
        for (int c = 0; c < B; ++c)
          o[c] = pr[c] != 0.0 ? da[c] : db[c];
      }
#if OP_PROGRAM_OMP_SIMD
#pragma omp simd
#endif
      for (int c = 0; c < B; ++c)
        vd[c] = pr[c] != 0.0 ? va[c] : vb[c];
      break;
    }
    case opc::store:
    {
      const double *src = reg_val(I.a);
      const size_t slot = static_cast<size_t>(I.d);
      for (int c = 0; c < nb; ++c)
      {
        const double v = src[c];
        V[blk[c] * n_ops + slot] = v;
        n_bad += !std::isfinite(v);
        double *dst = D + (blk[c] * n_ops + slot) * nv;
        for (size_t k = 0; k < nv; ++k)
        {
          const double dv = ((I.ma >> k) & 1u) ? reg_col(I.a, k)[c] : 0.0;
          dst[k] = dv;
          n_bad += !std::isfinite(dv);
        }
      }
      break;
    }
    }
  }
  return n_bad;
}
} // namespace op_program_detail

/**
 * @brief Run a program for a batch of cells on the host: OpenMP over tiles of B cells, one register file per thread.
 *
 * Cell c of the batch (0 <= c < n) is the engine block idxs[c]; its fields are F[c*n_fields + j] and its field
 * gradients dF[(c*n_fields + j)*n_y + jj]. Every engine operator of the block is written: values at
 * V[idxs[c]*n_ops + slot], gradients at D[(idxs[c]*n_ops + slot)*n_vars + k]. Cells are independent, so the result
 * does not depend on the number of threads. Instantiate it only in translation units compiled without floating-point
 * contraction (-ffp-contract=off), so that the arithmetic replays the dual numbers exactly.
 *
 * @return number of non-finite values and gradient entries stored
 */
template <int B = op_program_cpu_tile>
inline long long op_program_execute_cpu(const op_program &P, const int n, const int *idxs, const double *X,
                                        const double *F, const double *dF, double *V, double *D)
{
  if (n <= 0)
    return 0;
  const int n_tiles = (n + B - 1) / B;
  const size_t nf = static_cast<size_t>(P.get_n_fields());
  const size_t ny = static_cast<size_t>(P.get_n_y());
  const size_t n_reg_vals = static_cast<size_t>(P.get_n_regs()) * B;
  const size_t n_reg_ders = n_reg_vals * static_cast<size_t>(P.get_n_vars());
  long long n_bad = 0;
#ifdef _OPENMP
#pragma omp parallel if (n >= op_program_omp_min_batch) reduction(+ : n_bad)
#endif
  {
    std::vector<double> rv(n_reg_vals), rd(n_reg_ders);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int t = 0; t < n_tiles; ++t)
    {
      const int c0 = t * B;
      const int nb = std::min(B, n - c0);
      n_bad += op_program_detail::run_tile<B>(P, nb, idxs + c0, X, F + static_cast<size_t>(c0) * nf,
                                              dF + static_cast<size_t>(c0) * nf * ny, V, D, rv.data(), rd.data());
    }
  }
  return n_bad;
}

#endif /* OP_PROGRAM_HPP */
