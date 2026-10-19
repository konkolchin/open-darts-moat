"""Vectorised forward-mode dual numbers for operator composition.

A :class:`Dual` carries a batch of values ``val`` (shape ``(n,)``) together with
their gradients ``der`` (shape ``(n, nd)``) with respect to ``nd`` independent
variables. Every arithmetic operation propagates the gradient exactly (product
and chain rules), so an operator written as ordinary numpy algebra on Duals
yields both its value and its full gradient for all ``n`` cells at once.

Only what the physics compositions need is provided: ``+ - * /``, constant
powers, ``exp``/``log``/``sqrt``, piecewise selection (``where``/``minimum``/
``maximum``, derivative of the selected branch) and ``sum``. Numpy scalars and
arrays broadcast as constants (zero gradient). ``==`` and ``!=`` raise
``TypeError``: on a batch of cells they have no single truth value.

:class:`DualAlgebra` is the namespace of the non-operator functions for compositions
written once and also traced into operator programs
(:mod:`darts.physics.base.op_program`).
"""

import numpy as np


class Dual:
    __array_priority__ = 1000  # numpy defers to the reflected operators below
    __slots__ = ('val', 'der')

    def __init__(self, val, der):
        self.val = np.asarray(val, dtype=float)
        self.der = np.asarray(der, dtype=float)

    # ------------------------------------------------------------ constructors
    @classmethod
    def const(cls, val, nd: int):
        """Constant (zero gradient) with ``nd`` gradient columns."""
        val = np.asarray(val, dtype=float)
        return cls(val, np.zeros(val.shape + (nd,)))

    @classmethod
    def var(cls, val, k: int, nd: int):
        """Independent variable number ``k`` of ``nd`` (unit gradient column)."""
        val = np.asarray(val, dtype=float)
        der = np.zeros(val.shape + (nd,))
        der[..., k] = 1.0
        return cls(val, der)

    @classmethod
    def field(cls, val, dval_dy, y_axes, nd: int):
        """Quantity known with its gradient ``dval_dy`` (shape ``(n, ny)``) with
        respect to the subset ``y_axes`` of the ``nd`` variables (chain rule for a
        coordinate projection ``y = x[y_axes]``)."""
        val = np.asarray(val, dtype=float)
        der = np.zeros(val.shape + (nd,))
        der[..., y_axes] = dval_dy
        return cls(val, der)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _lift(o, like):
        if isinstance(o, Dual):
            return o
        return Dual.const(
            np.broadcast_to(np.asarray(o, dtype=float), like.val.shape),
            like.der.shape[-1],
        )

    def _scaled(self, s):
        """Gradient rows scaled by the per-cell factor ``s``."""
        return self.der * np.asarray(s)[..., None]

    # ------------------------------------------------------------- arithmetic
    def __add__(self, o):
        o = self._lift(o, self)
        return Dual(self.val + o.val, self.der + o.der)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.val, -self.der)

    def __sub__(self, o):
        o = self._lift(o, self)
        return Dual(self.val - o.val, self.der - o.der)

    def __rsub__(self, o):
        o = self._lift(o, self)
        return Dual(o.val - self.val, o.der - self.der)

    def __mul__(self, o):
        o = self._lift(o, self)
        return Dual(self.val * o.val, self._scaled(o.val) + o._scaled(self.val))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o, self)
        inv = 1.0 / o.val
        return Dual(self.val * inv, self._scaled(inv) - o._scaled(self.val * inv * inv))

    def __rtruediv__(self, o):
        return self._lift(o, self).__truediv__(self)

    def __pow__(self, e):
        e = float(e)  # constant exponent
        return Dual(self.val**e, self._scaled(e * self.val ** (e - 1.0)))

    # -------------------------------------------------- elementary functions
    def exp(self):
        v = np.exp(self.val)
        return Dual(v, self._scaled(v))

    def log(self):
        return Dual(np.log(self.val), self._scaled(1.0 / self.val))

    def sqrt(self):
        v = np.sqrt(self.val)
        return Dual(v, self._scaled(0.5 / v))

    # ----------------------------------------------------------- comparisons
    def _equality(self, o):
        raise TypeError(
            'an equality test on a Dual array has no single truth value: select '
            'branches with where / minimum / maximum'
        )

    __eq__ = __ne__ = _equality
    __hash__ = object.__hash__  # a class that defines __eq__ is otherwise unhashable

    # --------------------------------------------------------------- piecewise
    @staticmethod
    def where(cond, a, b):
        ref = a if isinstance(a, Dual) else b
        a, b = Dual._lift(a, ref), Dual._lift(b, ref)
        c = np.asarray(cond)
        return Dual(np.where(c, a.val, b.val), np.where(c[..., None], a.der, b.der))

    @staticmethod
    def minimum(a, b):
        ref = a if isinstance(a, Dual) else b
        a, b = Dual._lift(a, ref), Dual._lift(b, ref)
        return Dual.where(a.val <= b.val, a, b)

    @staticmethod
    def maximum(a, b):
        ref = a if isinstance(a, Dual) else b
        a, b = Dual._lift(a, ref), Dual._lift(b, ref)
        return Dual.where(a.val >= b.val, a, b)

    @staticmethod
    def sum(items):
        it = iter(items)
        acc = next(it)
        for x in it:
            acc = acc + x
        return acc


class DualAlgebra:
    """Algebra namespace ``A`` of a composition ``compose(A, x, f)`` evaluated on
    :class:`Dual` arrays: the functions that are not operators. The tracing
    counterpart is :class:`~darts.physics.base.op_program.TapeBuilder`."""

    minimum = staticmethod(Dual.minimum)
    maximum = staticmethod(Dual.maximum)
    sum = staticmethod(Dual.sum)
