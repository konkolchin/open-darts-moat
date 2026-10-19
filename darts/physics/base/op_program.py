"""Operator programs: a composition written once, run on dual numbers or natively.

A composition is a Python function ``compose(A, x, f) -> {slot: expression}`` written
with ordinary arithmetic (``+ - * /``, ``**`` with a constant exponent, ``exp``, ``log``,
``sqrt``) on

* ``x(k)``: entry ``k`` of the engine state (gradient: the unit column ``k``);
* ``f(j)``: field ``j`` of a fields provider (gradient: ``dF/dy`` on the table axes
  ``y_axes``, zero in the other state columns);

and on the namespace ``A`` for what is not an operator: ``A.minimum`` and ``A.maximum``
(derivative of the selected branch, a tie keeps the first argument) and ``A.sum`` (left
fold). The same function runs on two backends:

* :class:`~darts.physics.base.dual.Dual` arrays with
  :class:`~darts.physics.base.dual.DualAlgebra`: values and exact gradients for a batch
  of cells in numpy;
* a :class:`TapeBuilder`, which records the operations as SSA nodes (hash-consed, so a
  repeated sub-expression is recorded once); :func:`finish` compiles them into an
  :class:`OpProgram` for the native executors (``darts.interpolators.op_program`` and
  ``operator_set_program_evaluator``: C++ on CPU, CUDA on GPU).

The program replays the dual-number formulas operation by operation with the operand
order of :class:`Dual`. On finite results, :meth:`OpProgram.run_numpy` and the native
executors (compiled without floating-point contraction) give the :class:`Dual` values
bitwise and its gradients under IEEE ``==``: they read and store exact ``+0.0`` outside
the gradient masks, so the sign of a zero entry may differ. ``pow``, ``exp`` and ``log``
may differ by a few ulp between libm implementations.

Encoding, shared with the C++ ``op_program``:

* ``code``: int32 ``[n, 6]``, one instruction ``(op, d, a, b, c, mask)`` per row.
  ``op`` is an :class:`Op`; ``d`` the destination register (for ``STORE`` the engine
  operator slot); ``a`` and ``b`` operand registers or -1; ``c`` the state index
  (``STATE``), the field index (``FIELD``), the predicate register (``SELECT``) or -1;
  ``mask`` the bitmask of the gradient columns that are structurally non-zero in the
  result (for ``STORE``: the mask of the stored register).
* ``imm``: float64 ``[n]``, the ``CONST`` value or the ``POWC`` exponent, 0 otherwise.
* ``passthrough``: int32 ``[m, 2]``, rows ``(slot, field)`` copied from the provider with
  their gradients on ``y_axes`` and exact zeros in the other columns.
* ``y_axes`` (table axes in state coordinates), ``n_regs``, ``n_vars`` (engine state
  width, at most 32), ``n_ops`` (engine operator count) and ``n_fields`` (operator stride
  of the provider, possibly padded beyond the meaningful fields).

Every engine slot is written exactly once per cell, by a passthrough row or by one
``STORE``. A destination register may coincide with the operand register ``a`` or ``b``
(executors read the operands first), never with the predicate of a ``SELECT``.
"""

from enum import IntEnum

import numpy as np

__all__ = [
    'MAX_VARS',
    'Op',
    'OpProgram',
    'Sym',
    'TapeBuilder',
    'TraceError',
    'finish',
    'trace_program',
]

MAX_VARS = 32  # gradient masks are 32-bit words


class Op(IntEnum):
    """Instruction codes of an :class:`OpProgram` (the values are part of the encoding)."""

    STATE = 0
    FIELD = 1
    CONST = 2
    ADD = 3
    SUB = 4
    MUL = 5
    DIV = 6
    NEG = 7
    POWC = 8
    EXP = 9
    LOG = 10
    SQRT = 11
    LE = 12
    GE = 13
    SELECT = 14
    STORE = 15


_BINARY = frozenset((Op.ADD, Op.SUB, Op.MUL, Op.DIV))
_UNARY = frozenset((Op.NEG, Op.POWC, Op.EXP, Op.LOG, Op.SQRT))
_COMPARE = frozenset((Op.LE, Op.GE))
_LOADS = frozenset((Op.STATE, Op.FIELD, Op.CONST))
_OPCODES = frozenset(int(o) for o in Op)


class TraceError(TypeError):
    """An operation on a traced value that an operator program cannot represent."""


# numpy functions that Dual evaluates through numpy's object loop (method calls), traced
# as the same methods; the reflected method is used when the constant comes first
_UFUNC_UNARY = {np.exp: 'exp', np.log: 'log', np.sqrt: 'sqrt', np.negative: '__neg__'}
_UFUNC_BINARY = {
    np.add: ('__add__', '__radd__'),
    np.subtract: ('__sub__', '__rsub__'),
    np.multiply: ('__mul__', '__rmul__'),
    np.divide: ('__truediv__', '__rtruediv__'),
    np.power: ('__pow__', None),
}


class Sym:
    """A traced value: node ``id`` of the :class:`TapeBuilder` ``tb``.

    Supports the arithmetic of :class:`~darts.physics.base.dual.Dual` with the same
    operand order, so the recorded program replays the dual formulas exactly.
    Branching on a traced value, converting it to a number, comparing it (also with
    ``==`` and ``!=``) and numpy functions that :class:`Dual` does not evaluate
    identically raise :class:`TraceError`.
    """

    __slots__ = ('tb', 'id')
    __array_priority__ = 1000  # as Dual: numpy defers to the reflected operators

    def __init__(self, tb, id_):
        self.tb, self.id = tb, id_

    def __repr__(self):
        return f'<Sym #{self.id} {Op(self.tb.nodes[self.id][0]).name.lower()}>'

    # ---------------------------------------------------- arithmetic (as Dual)
    def __add__(self, o):
        return self.tb._binary(Op.ADD, self, o)

    __radd__ = __add__

    def __sub__(self, o):
        return self.tb._binary(Op.SUB, self, o)

    def __rsub__(self, o):
        return self.tb._binary(Op.SUB, o, self)

    def __mul__(self, o):
        return self.tb._binary(Op.MUL, self, o)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self.tb._binary(Op.DIV, self, o)

    def __rtruediv__(self, o):
        return self.tb._binary(Op.DIV, o, self)

    def __neg__(self):
        return self.tb._emit(Op.NEG, self.id)

    def __pow__(self, e):
        if isinstance(e, Sym):
            raise TraceError(
                'only constant exponents can be traced: write (e * x.log()).exp()'
            )
        return self.tb._emit(Op.POWC, self.id, imm=float(e))

    def exp(self):
        return self.tb._emit(Op.EXP, self.id)

    def log(self):
        return self.tb._emit(Op.LOG, self.id)

    def sqrt(self):
        return self.tb._emit(Op.SQRT, self.id)

    # ------------------------------------------------------- not traceable
    def __bool__(self):
        raise TraceError(
            'a Python branch on a traced value cannot be traced: use A.minimum / A.maximum'
        )

    def __float__(self):
        raise TraceError('a traced value has no numeric value at trace time')

    __int__ = __float__

    def _compare(self, o):
        raise TraceError(
            'a comparison of traced values cannot be traced: use A.minimum / A.maximum'
        )

    __lt__ = __le__ = __gt__ = __ge__ = _compare

    def _equality(self, o):
        raise TraceError(
            'an equality test on a traced value cannot be traced: the program would '
            'keep the branch taken at trace time for every state'
        )

    __eq__ = __ne__ = _equality
    __hash__ = object.__hash__  # a class that defines __eq__ is otherwise unhashable

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method == '__call__' and not kwargs:
            if len(inputs) == 1 and ufunc in _UFUNC_UNARY:
                return getattr(inputs[0], _UFUNC_UNARY[ufunc])()
            if len(inputs) == 2 and ufunc in _UFUNC_BINARY:
                direct, reflected = _UFUNC_BINARY[ufunc]
                x, y = inputs
                if isinstance(x, Sym):
                    return getattr(x, direct)(y)
                if reflected is not None:
                    return getattr(y, reflected)(x)
        hint = (
            ': use A.minimum / A.maximum'
            if ufunc in (np.minimum, np.maximum, np.fmin, np.fmax)
            else ''
        )
        raise TraceError(f'numpy.{ufunc.__name__} cannot be traced{hint}')


class TapeBuilder:
    """Algebra namespace that records a composition as SSA nodes.

    Used in place of :class:`~darts.physics.base.dual.DualAlgebra`: :meth:`var` and
    :meth:`field` give the traced inputs, :meth:`minimum`, :meth:`maximum` and
    :meth:`sum` mirror the :class:`~darts.physics.base.dual.Dual` functions. Every
    node is recorded once: an operation repeated on the same operands (or a repeated
    constant) returns the existing node.

    :param n_vars: engine state width, i.e. the number of gradient columns (at most 32)
    :param y_axes: table axes in state coordinates (the gradient columns of the fields)
    """

    def __init__(self, n_vars, y_axes):
        self.n_vars = int(n_vars)
        self.y_axes = [int(k) for k in y_axes]
        _check_layout(self.n_vars, self.y_axes)
        self.nodes = []  # (op, a, b, c, imm) in creation (= topological) order
        self._index = {}

    def _emit(self, op, a=-1, b=-1, c=-1, imm=0.0):
        imm = float(imm)
        key = (int(op), a, b, c, imm.hex())  # hex: keeps -0.0 and 0.0 apart
        i = self._index.get(key)
        if i is None:
            i = len(self.nodes)
            self.nodes.append((int(op), a, b, c, imm))
            self._index[key] = i
        return Sym(self, i)

    def _binary(self, op, a, b):
        a, b = self.lift(a), self.lift(b)
        return self._emit(op, a.id, b.id)

    def lift(self, o):
        """``o`` as a traced value: a :class:`Sym` of this builder as it is, a number or
        a one-element array as a constant."""
        if isinstance(o, Sym):
            if o.tb is not self:
                raise TraceError('the value was traced by another TapeBuilder')
            return o
        if isinstance(o, int | float | np.integer | np.floating):
            return self._emit(Op.CONST, imm=float(o))
        if isinstance(o, np.ndarray) and o.size == 1:
            return self._emit(Op.CONST, imm=float(o.item()))
        raise TraceError(
            f'{type(o).__name__} cannot be traced: only scalar constants and traced values'
        )

    def var(self, k):
        """State entry ``k`` (gradient: unit column ``k``)."""
        k = int(k)
        if not 0 <= k < self.n_vars:
            raise ValueError(f'state index {k} outside [0, {self.n_vars})')
        return self._emit(Op.STATE, c=k)

    def field(self, j):
        """Field ``j`` of the provider (gradient on ``y_axes``)."""
        j = int(j)
        if j < 0:
            raise ValueError(f'field index {j} is negative')
        return self._emit(Op.FIELD, c=j)

    def const(self, v):
        """Constant ``v`` (zero gradient)."""
        return self.lift(v)

    def _select_pair(self, a, b):
        if not (isinstance(a, Sym) or isinstance(b, Sym)):
            raise TraceError('minimum / maximum need at least one traced argument')
        return self.lift(a), self.lift(b)

    def minimum(self, a, b):
        """``a`` where ``a <= b``, else ``b`` (:meth:`Dual.minimum`)."""
        a, b = self._select_pair(a, b)
        p = self._emit(Op.LE, a.id, b.id)
        return self._emit(Op.SELECT, a.id, b.id, p.id)

    def maximum(self, a, b):
        """``a`` where ``a >= b``, else ``b`` (:meth:`Dual.maximum`)."""
        a, b = self._select_pair(a, b)
        p = self._emit(Op.GE, a.id, b.id)
        return self._emit(Op.SELECT, a.id, b.id, p.id)

    @staticmethod
    def sum(items):
        """Left fold ``((x0 + x1) + x2) + ...`` (:meth:`Dual.sum`)."""
        it = iter(items)
        acc = next(it)
        for x in it:
            acc = acc + x
        return acc


def _check_layout(n_vars, y_axes):
    if not 1 <= n_vars <= MAX_VARS:
        raise ValueError(f'n_vars = {n_vars} outside [1, {MAX_VARS}]')
    if not y_axes or len(set(y_axes)) != len(y_axes):
        raise ValueError(
            f'y_axes {y_axes} must be distinct state indices, at least one'
        )
    if not all(0 <= k < n_vars for k in y_axes):
        raise ValueError(f'y_axes {y_axes} must be state indices < {n_vars}')


def _operands(node):
    """Node ids a node reads: ``a``, ``b`` and the predicate of a ``SELECT``."""
    op, a, b, c, _ = node
    return [o for o in (a, b, c if op == Op.SELECT else -1) if o >= 0]


def _int32(mask):
    """A 32-bit mask in the int32 ``code`` array (bit 31 as the sign bit)."""
    return mask - (1 << 32) if mask >> 31 else mask


def _columns(mask):
    mask &= 0xFFFFFFFF
    return [k for k in range(mask.bit_length()) if mask >> k & 1]


def finish(tb, out, passthrough, n_ops, n_fields):
    """Compile traced outputs into an :class:`OpProgram`.

    Passes: dead-code elimination (only nodes the stores depend on are kept, in trace
    order), gradient masks, each store placed right after the instruction defining its
    value (slots in ascending order), linear-scan register allocation (an operand
    register is reused for the result at its last use; a ``SELECT`` predicate only
    after the result is allocated) and validation.

    :param tb: the :class:`TapeBuilder` the outputs were traced with
    :param out: ``{slot: Sym}``, the composed engine operator slots
    :param passthrough: ``{slot: field}``, slots copied from the provider
    :param n_ops: engine operator count; every slot ``0..n_ops-1`` must be in exactly
        one of ``out`` and ``passthrough``
    :param n_fields: operator stride of the fields provider
    :returns: the validated program
    :raises ValueError: if the slots are not covered exactly once or an index is out
        of range
    """
    stores = {}
    for slot, s in out.items():
        if not isinstance(s, Sym) or s.tb is not tb:
            raise TraceError(
                f'operator slot {slot}: {type(s).__name__} is not a value traced by this '
                'TapeBuilder'
            )
        stores[int(slot)] = s.id
    nodes = tb.nodes

    live = [False] * len(nodes)
    stack = list(stores.values())
    while stack:
        i = stack.pop()
        if not live[i]:
            live[i] = True
            stack.extend(_operands(nodes[i]))
    order = [i for i, is_live in enumerate(live) if is_live]

    ymask = sum(1 << k for k in tb.y_axes)
    mask = {}
    for i in order:
        op, a, b, c, _ = nodes[i]
        if op == Op.STATE:
            mask[i] = 1 << c
        elif op == Op.FIELD:
            mask[i] = ymask
        elif op == Op.CONST or op in _COMPARE:
            mask[i] = 0
        elif op in _UNARY:
            mask[i] = mask[a]
        else:  # binary arithmetic and SELECT (the predicate carries no gradient)
            mask[i] = mask[a] | mask[b]

    last_use = {}
    for k, i in enumerate(order):
        for o in _operands(nodes[i]):
            last_use[o] = k
    stored_by = {}
    for slot in sorted(stores):
        stored_by.setdefault(stores[slot], []).append(slot)

    reg, free, n_regs = {}, [], 0
    rows, imms = [], []
    for k, i in enumerate(order):
        op, a, b, c, imm = nodes[i]
        pred = c if op == Op.SELECT else -1
        for o in dict.fromkeys((a, b)):
            if o >= 0 and o != pred and last_use[o] == k:
                free.append(reg[o])
        if free:
            r = free.pop()
        else:
            r, n_regs = n_regs, n_regs + 1
        reg[i] = r
        ra = reg[a] if a >= 0 else -1
        rb = reg[b] if b >= 0 else -1
        rc = reg[pred] if pred >= 0 else c
        rows.append((op, r, ra, rb, rc, _int32(mask[i])))
        imms.append(imm)
        for slot in stored_by.get(i, ()):
            rows.append((int(Op.STORE), slot, r, -1, -1, _int32(mask[i])))
            imms.append(0.0)
        if i not in last_use:  # read only by its own stores
            free.append(r)
        if pred >= 0 and last_use[pred] == k:
            free.append(reg[pred])

    return OpProgram(
        code=np.array(rows, dtype=np.int32).reshape(-1, 6),
        imm=np.array(imms, dtype=np.float64),
        passthrough=np.array(
            sorted((int(s), int(j)) for s, j in passthrough.items()), dtype=np.int32
        ).reshape(-1, 2),
        y_axes=tb.y_axes,
        n_regs=n_regs,
        n_vars=tb.n_vars,
        n_ops=n_ops,
        n_fields=n_fields,
        n_traced=len(nodes),
    )


def trace_program(compose, n_vars, y_axes, n_ops, n_fields, passthrough=None):
    """Trace ``compose(A, x, f) -> {slot: expression}`` into an :class:`OpProgram`.

    :param compose: the composition (see the module documentation)
    :param n_vars: engine state width
    :param y_axes: table axes in state coordinates
    :param n_ops: engine operator count
    :param n_fields: operator stride of the fields provider
    :param passthrough: ``{slot: field}`` for the slots ``compose`` does not return;
        by default each of them copies the field of the same index
    :returns: the validated program
    """
    tb = TapeBuilder(n_vars, y_axes)
    out = compose(tb, tb.var, tb.field)
    if passthrough is None:
        passthrough = {slot: slot for slot in range(int(n_ops)) if slot not in out}
    return finish(tb, out, passthrough, n_ops, n_fields)


# ------------------------------------------------------- dual formulas (as Dual)
def _dual_add(va, da, vb, db):
    return va + vb, da + db


def _dual_sub(va, da, vb, db):
    return va - vb, da - db


def _dual_mul(va, da, vb, db):
    return va * vb, da * vb[:, None] + db * va[:, None]


def _dual_div(va, da, vb, db):
    inv = 1.0 / vb
    return va * inv, da * inv[:, None] - db * (va * inv * inv)[:, None]


def _dual_neg(va, da, e):
    return -va, -da


def _dual_powc(va, da, e):
    return va**e, da * (e * va ** (e - 1.0))[:, None]


def _dual_exp(va, da, e):
    v = np.exp(va)
    return v, da * v[:, None]


def _dual_log(va, da, e):
    return np.log(va), da * (1.0 / va)[:, None]


def _dual_sqrt(va, da, e):
    v = np.sqrt(va)
    return v, da * (0.5 / v)[:, None]


_DUAL_BINARY = {
    Op.ADD: _dual_add,
    Op.SUB: _dual_sub,
    Op.MUL: _dual_mul,
    Op.DIV: _dual_div,
}
_DUAL_UNARY = {
    Op.NEG: _dual_neg,
    Op.POWC: _dual_powc,
    Op.EXP: _dual_exp,
    Op.LOG: _dual_log,
    Op.SQRT: _dual_sqrt,
}


class OpProgram:
    """A compiled operator program (see the module documentation for the encoding).

    Constructed by :func:`finish` / :func:`trace_program`; the constructor validates.

    :ivar code: int32 ``[n, 6]`` instructions ``(op, d, a, b, c, mask)``
    :ivar imm: float64 ``[n]`` immediates
    :ivar passthrough: int32 ``[m, 2]`` rows ``(slot, field)``
    :ivar y_axes: int32 table axes in state coordinates
    :ivar n_regs: registers used
    :ivar n_vars: engine state width (gradient columns)
    :ivar n_ops: engine operator count
    :ivar n_fields: operator stride of the fields provider
    :ivar n_traced: nodes recorded by the tracer before dead-code elimination
    """

    def __init__(
        self,
        code,
        imm,
        passthrough,
        y_axes,
        n_regs,
        n_vars,
        n_ops,
        n_fields,
        n_traced=None,
    ):
        self.code = np.ascontiguousarray(code, dtype=np.int32).reshape(-1, 6)
        self.imm = np.ascontiguousarray(imm, dtype=np.float64).reshape(-1)
        self.passthrough = np.ascontiguousarray(passthrough, dtype=np.int32).reshape(
            -1, 2
        )
        self.y_axes = np.ascontiguousarray(y_axes, dtype=np.int32).reshape(-1)
        self.n_regs, self.n_vars = int(n_regs), int(n_vars)
        self.n_ops, self.n_fields = int(n_ops), int(n_fields)
        self.n_traced = n_traced
        self.validate()

    @property
    def n_instructions(self):
        return len(self.code)

    @property
    def stored_slots(self):
        """Engine slots written by the program (ascending)."""
        return sorted(self.code[self.code[:, 0] == Op.STORE, 1].tolist())

    def __repr__(self):
        return (
            f'OpProgram(n_vars={self.n_vars}, n_ops={self.n_ops}, '
            f'n_fields={self.n_fields}, instructions={self.n_instructions}, '
            f'stores={len(self.stored_slots)}, passthrough={len(self.passthrough)}, '
            f'registers={self.n_regs})'
        )

    def validate(self):
        """Check the encoding: shapes and bounds, every operand register defined before
        it is read, masks equal to those implied by the operands, no ``SELECT`` writing
        its predicate register, and every engine slot written exactly once.

        :raises ValueError: at the first violation
        """
        if self.imm.shape != (len(self.code),):
            raise ValueError('imm must hold one immediate per instruction')
        _check_layout(self.n_vars, self.y_axes.tolist())
        if self.n_ops < 1 or self.n_fields < 1 or self.n_regs < 0:
            raise ValueError('n_ops and n_fields must be positive, n_regs non-negative')
        ymask = sum(1 << k for k in self.y_axes.tolist())
        regmask = [None] * self.n_regs  # mask of the value a register holds
        written = np.zeros(self.n_ops, dtype=np.int64)
        for n, (op, d, a, b, c, m) in enumerate(self.code.tolist()):
            m &= 0xFFFFFFFF
            if op == Op.STORE:
                self._check_store(n, d, a, b, c, m, regmask)
                written[d] += 1
            else:
                regmask[d] = self._check_instruction(
                    n, op, d, a, b, c, m, regmask, ymask
                )
        for slot, j in self.passthrough.tolist():
            if not 0 <= slot < self.n_ops or not 0 <= j < self.n_fields:
                raise ValueError(f'passthrough ({slot}, {j}) out of range')
            written[slot] += 1
        missing = np.flatnonzero(written == 0).tolist()
        repeated = np.flatnonzero(written > 1).tolist()
        if missing or repeated:
            raise ValueError(
                f'every operator slot must be written exactly once: not written '
                f'{missing}, written more than once {repeated}'
            )

    def _check_reg(self, n, r, regmask):
        if not 0 <= r < self.n_regs or regmask[r] is None:
            raise ValueError(f'instruction {n}: register {r} read before it is defined')
        return regmask[r]

    def _check_store(self, n, d, a, b, c, m, regmask):
        if not 0 <= d < self.n_ops:
            raise ValueError(
                f'instruction {n}: store slot {d} outside [0, {self.n_ops})'
            )
        if b != -1 or c != -1:
            raise ValueError(f'instruction {n}: a store reads one register only')
        if self._check_reg(n, a, regmask) != m:
            raise ValueError(f'instruction {n}: store mask differs from its register')

    def _check_instruction(self, n, op, d, a, b, c, m, regmask, ymask):
        """Bounds and the derived mask of one non-store instruction."""
        if op not in _OPCODES:
            raise ValueError(f'instruction {n}: unknown opcode {op}')
        if not 0 <= d < self.n_regs:
            raise ValueError(
                f'instruction {n}: register {d} outside [0, {self.n_regs})'
            )
        reads_b = op in _BINARY or op in _COMPARE or op == Op.SELECT
        reads_a = reads_b or op in _UNARY
        if (a >= 0) != reads_a or (b >= 0) != reads_b or min(a, b) < -1:
            raise ValueError(f'instruction {n}: operands do not match {Op(op).name}')
        ma = self._check_reg(n, a, regmask) if reads_a else 0
        mb = self._check_reg(n, b, regmask) if reads_b else 0
        if op == Op.STATE:
            ok = 0 <= c < self.n_vars
            expected = 1 << c if ok else 0
        elif op == Op.FIELD:
            ok, expected = 0 <= c < self.n_fields, ymask
        elif op == Op.SELECT:
            self._check_reg(n, c, regmask)
            ok, expected = c != d, ma | mb
        else:
            ok = c == -1
            expected = 0 if op in _LOADS or op in _COMPARE else ma | mb
        if not ok:
            raise ValueError(f'instruction {n}: invalid c = {c} for {Op(op).name}')
        if m != expected:
            raise ValueError(f'instruction {n}: mask {m:#x} != {expected:#x}')
        return m

    def slots_using(self, opcodes):
        """Composed slots whose value depends on an instruction with one of ``opcodes``,
        e.g. ``{Op.POWC, Op.EXP, Op.LOG}``: the rows in which executors built on
        different libm implementations may differ by a few ulp."""
        opcodes = {int(o) for o in opcodes}
        uses = [False] * self.n_regs
        slots = set()
        for op, d, a, b, c, _ in self.code.tolist():
            if op == Op.STORE:
                if uses[a]:
                    slots.add(d)
                continue
            reads = (a, b, c if op == Op.SELECT else -1)
            uses[d] = op in opcodes or any(r >= 0 and uses[r] for r in reads)
        return sorted(slots)

    def run_numpy(self, X, F, dF):
        """Reference executor: dense dual numbers in numpy with the formulas of
        :class:`~darts.physics.base.dual.Dual` (equal to it inside the stored masks);
        stores write exact zeros outside the mask, as the native executors do.

        :param X: states ``(n, n_vars)``
        :param F: fields ``(n, k)``, ``k`` covering every field index the program reads
        :param dF: field gradients on ``y_axes``, ``(n, k, len(y_axes))``
        :returns: operator values ``(n, n_ops)`` and gradients ``(n, n_ops, n_vars)``
        """
        X, F, dF = (np.asarray(a, dtype=float) for a in (X, F, dF))
        n, nd = X.shape
        if nd != self.n_vars:
            raise ValueError(f'X has {nd} columns, the program {self.n_vars} variables')
        if F.ndim != 2 or F.shape[0] != n or dF.shape != F.shape + (len(self.y_axes),):
            raise ValueError('F must be (n, k) and dF (n, k, len(y_axes))')
        fields = self.code[self.code[:, 0] == Op.FIELD, 4].tolist()
        fields += self.passthrough[:, 1].tolist()
        if fields and max(fields) >= F.shape[1]:
            raise ValueError(
                f'the program reads field {max(fields)}, F has {F.shape[1]}'
            )
        y = self.y_axes
        V = np.zeros((n, self.n_ops))
        D = np.zeros((n, self.n_ops, nd))
        for slot, j in self.passthrough.tolist():
            V[:, slot] = F[:, j]
            D[:, slot, y] = dF[:, j, :]
        zero = np.zeros((n, nd))  # shared: register arrays are never written in place
        regs = [None] * self.n_regs
        for (op, d, a, b, c, m), imm in zip(
            self.code.tolist(), self.imm.tolist(), strict=True
        ):
            if op == Op.STORE:
                va, da = regs[a]
                cols = _columns(m)
                V[:, d] = va
                D[:, d, cols] = da[:, cols]
            elif op == Op.STATE:
                der = np.zeros((n, nd))
                der[:, c] = 1.0
                regs[d] = (X[:, c], der)
            elif op == Op.FIELD:
                der = np.zeros((n, nd))
                der[:, y] = dF[:, c, :]
                regs[d] = (F[:, c], der)
            elif op == Op.CONST:
                regs[d] = (np.full(n, imm), zero)
            elif op in _BINARY:
                regs[d] = _DUAL_BINARY[op](*regs[a], *regs[b])
            elif op in _UNARY:
                regs[d] = _DUAL_UNARY[op](*regs[a], imm)
            elif op == Op.LE:
                regs[d] = ((regs[a][0] <= regs[b][0]).astype(float), zero)
            elif op == Op.GE:
                regs[d] = ((regs[a][0] >= regs[b][0]).astype(float), zero)
            else:  # SELECT
                (va, da), (vb, db) = regs[a], regs[b]
                p = regs[c][0] != 0.0
                regs[d] = (np.where(p, va, vb), np.where(p[:, None], da, db))
        return V, D

    def disassemble(self):
        """Readable listing: one line per instruction with the gradient columns of its
        result, then the passthrough routes ``slot<-field``."""
        lines = [f'; {self!r}']
        for (op, d, a, b, c, m), imm in zip(
            self.code.tolist(), self.imm.tolist(), strict=True
        ):
            name = Op(op).name.lower()
            if op == Op.STORE:
                lines.append(f'  store op[{d}] <- r{a}')
                continue
            if op in (Op.STATE, Op.FIELD):
                text = f'r{d} = {name} {c}'
            elif op == Op.CONST:
                text = f'r{d} = const {imm!r}'
            elif op == Op.POWC:
                text = f'r{d} = powc r{a}, {imm!r}'
            elif op == Op.SELECT:
                text = f'r{d} = select r{c} ? r{a} : r{b}'
            else:
                text = f'r{d} = {name} ' + ', '.join(f'r{r}' for r in (a, b) if r >= 0)
            cols = ','.join(str(k) for k in _columns(m))
            lines.append(f'  {text:<36}; cols {{{cols}}}')
        if len(self.passthrough):
            routes = ', '.join(f'{s}<-{j}' for s, j in self.passthrough.tolist())
            lines.append(f'; passthrough {routes}')
        return '\n'.join(lines)

    def to_native(self):
        """The program as a ``darts.interpolators.op_program`` (flattened row-major
        lists), the input of ``operator_set_program_evaluator``.

        :raises ImportError: if ``darts.interpolators`` was built without it
        """
        try:
            from darts.interpolators import op_program
        except ImportError as exc:
            raise ImportError(
                'the native operator program needs darts.interpolators built with '
                'op_program / operator_set_program_evaluator'
            ) from exc
        return op_program(
            self.code.ravel().tolist(),
            self.imm.tolist(),
            self.passthrough.ravel().tolist(),
            self.y_axes.tolist(),
            self.n_regs,
            self.n_vars,
            self.n_ops,
            self.n_fields,
        )
