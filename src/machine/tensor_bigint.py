"""Exact bounded big integers and rationals on a torch device.

Numbers use little-endian base-10^4 limbs (16 limbs = 64 decimal digits) in
``int64`` tensors.  Every lane is independent, which is what lets the same
code run as one batch on a CPU, a CUDA GPU or another torch device.  The
algorithms are deliberately host-loop based: they express the dataflow, while
the elementwise arithmetic and masks remain on the tensor device.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from .ir import BASE, LIMBS, MAX_VALUE
from .reference import MachineFallback


L = LIMBS
W = L + 1


def _zeros(batch: int, width: int, device) -> torch.Tensor:
    return torch.zeros((batch, width), dtype=torch.int64, device=device)


def _is_zero_digits(digits: torch.Tensor) -> torch.Tensor:
    return ~(digits != 0).any(dim=1)


def _mag_cmp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return -1, 0 or 1 per lane comparing equal-width magnitudes."""
    batch, width = a.shape
    gt = torch.zeros(batch, dtype=torch.bool, device=a.device)
    lt = torch.zeros(batch, dtype=torch.bool, device=a.device)
    eq = torch.ones(batch, dtype=torch.bool, device=a.device)
    for i in range(width - 1, -1, -1):
        gt |= eq & (a[:, i] > b[:, i])
        lt |= eq & (a[:, i] < b[:, i])
        eq &= a[:, i] == b[:, i]
    return torch.where(gt, 1, torch.where(lt, -1, 0)).long()


def _add_mag(a: torch.Tensor, b: torch.Tensor):
    batch, width = a.shape
    out = _zeros(batch, width, a.device)
    carry = torch.zeros(batch, dtype=torch.int64, device=a.device)
    for i in range(width):
        s = a[:, i] + b[:, i] + carry
        out[:, i] = s % BASE
        carry = s // BASE
    return out, carry


def _sub_mag(a: torch.Tensor, b: torch.Tensor):
    """|a| - |b| for lanes with a >= b."""
    batch, width = a.shape
    out = _zeros(batch, width, a.device)
    borrow = torch.zeros(batch, dtype=torch.int64, device=a.device)
    for i in range(width):
        d = a[:, i] - b[:, i] - borrow
        under = d < 0
        out[:, i] = torch.where(under, d + BASE, d)
        borrow = under.long()
    return out, borrow


def _mul_small(a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Multiply every lane by an elementwise small integer m (|m| < BASE)."""
    batch, width = a.shape
    out = _zeros(batch, width, a.device)
    carry = torch.zeros(batch, dtype=torch.int64, device=a.device)
    for i in range(width):
        cur = a[:, i] * m + carry
        out[:, i] = cur % BASE
        carry = cur // BASE
    return out


@dataclass
class Big:
    digits: torch.Tensor
    neg: torch.Tensor

    def __post_init__(self):
        zero = _is_zero_digits(self.digits)
        self.neg = self.neg & ~zero

    @classmethod
    def from_ints(cls, values: list[int], device) -> "Big":
        batch = len(values)
        digits = _zeros(batch, L, device)
        neg = torch.zeros(batch, dtype=torch.bool, device=device)
        for row, value in enumerate(values):
            if value == 0:
                continue
            neg[row] = value < 0
            value = abs(value)
            for i in range(L):
                digits[row, i] = value % BASE
                value //= BASE
                if value == 0:
                    break
            if value:
                raise MachineFallback("64-digit bound exceeded")
        return cls(digits, neg)

    @classmethod
    def zero(cls, batch: int, device) -> "Big":
        return cls(_zeros(batch, L, device), torch.zeros(batch, dtype=torch.bool, device=device))

    @classmethod
    def one(cls, batch: int, device) -> "Big":
        digits = _zeros(batch, L, device)
        digits[:, 0] = 1
        return cls(digits, torch.zeros(batch, dtype=torch.bool, device=device))

    def is_zero(self) -> torch.Tensor:
        return _is_zero_digits(self.digits)

    def abs(self) -> "Big":
        return Big(self.digits, torch.zeros_like(self.neg))

    def negate(self) -> "Big":
        return Big(self.digits, ~self.neg)

    def to_ints(self) -> list[int]:
        rows = self.digits.tolist()
        signs = self.neg.tolist()
        out = []
        for digits, neg in zip(rows, signs):
            value = 0
            for digit in reversed(digits):
                value = value * BASE + digit
            out.append(-value if neg else value)
        return out


def _clean(big: Big) -> Big:
    zero = big.is_zero()
    return Big(big.digits, big.neg & ~zero)


def mag_add(a: Big, b: Big) -> tuple[Big, torch.Tensor]:
    digits, carry = _add_mag(a.digits, b.digits)
    return Big(digits, torch.zeros_like(a.neg)), carry != 0


def mag_sub(a: Big, b: Big) -> tuple[Big, torch.Tensor]:
    digits, borrow = _sub_mag(a.digits, b.digits)
    return Big(digits, torch.zeros_like(a.neg)), borrow != 0


def add(a: Big, b: Big) -> tuple[Big, torch.Tensor]:
    same = a.neg == b.neg
    cmp = _mag_cmp(a.digits, b.digits)
    a_ge = cmp >= 0
    large = torch.where(a_ge[:, None], a.digits, b.digits)
    small = torch.where(a_ge[:, None], b.digits, a.digits)
    diff, borrow = _sub_mag(large, small)
    total, carry = _add_mag(a.digits, b.digits)
    digits = torch.where(same[:, None], total, diff)
    sign = torch.where(same, a.neg, torch.where(a_ge, a.neg, b.neg))
    overflow = same & (carry != 0)
    return _clean(Big(digits, sign)), overflow


def neg(a: Big) -> Big:
    return a.negate()


def mul(a: Big, b: Big) -> tuple[Big, torch.Tensor]:
    batch = a.digits.shape[0]
    device = a.digits.device
    out = _zeros(batch, 2 * L, device)
    for i in range(L):
        carry = torch.zeros(batch, dtype=torch.int64, device=device)
        ai = a.digits[:, i]
        for j in range(L):
            cur = out[:, i + j] + ai * b.digits[:, j] + carry
            out[:, i + j] = cur % BASE
            carry = cur // BASE
        out[:, i + L] += carry
    overflow = (out[:, L:] != 0).any(dim=1)
    sign = a.neg ^ b.neg
    return _clean(Big(out[:, :L], sign)), overflow


def _divmod_abs_digits(a_digits: torch.Tensor, b_digits: torch.Tensor):
    """Unsigned long division.  b_digits must be nonzero in every lane."""
    batch = a_digits.shape[0]
    device = a_digits.device
    b_ext = torch.cat((b_digits, _zeros(batch, 1, device)), dim=1)
    rem = _zeros(batch, W, device)
    quotient = _zeros(batch, L, device)
    for pos in range(L - 1, -1, -1):
        # rem = rem * BASE + digit[pos]
        new_rem = torch.empty((batch, W), dtype=torch.int64, device=device)
        new_rem[:, 0] = a_digits[:, pos]
        new_rem[:, 1:] = rem[:, :L]
        lo = torch.zeros(batch, dtype=torch.int64, device=device)
        hi = torch.full((batch,), BASE - 1, dtype=torch.int64, device=device)
        for _ in range(14):
            mid = (lo + hi + 1) // 2
            prod = _mul_small(b_ext, mid)
            le = _mag_cmp(prod, new_rem) <= 0
            lo = torch.where(le, mid, lo)
            hi = torch.where(le, hi, mid - 1)
        quotient[:, pos] = lo
        prod = _mul_small(b_ext, lo)
        new_rem, _ = _sub_mag(new_rem, prod)
        rem = new_rem
    return quotient, rem[:, :L]


def divmod_abs(a: Big, b: Big) -> tuple[Big, Big]:
    quotient, remainder = _divmod_abs_digits(a.digits, b.digits)
    return (Big(quotient, torch.zeros_like(a.neg)),
            Big(remainder, torch.zeros_like(a.neg)))


def divmod_floor(a: Big, b: Big) -> tuple[Big, Big]:
    zero = b.is_zero()
    if bool(zero.any()):
        raise MachineFallback("division by zero")
    q, r = divmod_abs(a.abs(), b.abs())
    q = _clean(Big(q.digits, a.neg ^ b.neg))
    r = _clean(Big(r.digits, a.neg))
    # Python semantics: floor division rounds toward -infinity and the
    # remainder has the divisor's sign.
    if bool((a.neg ^ b.neg).any()) and bool((~r.is_zero()).any()):
        correction = a.neg ^ b.neg
        correction &= ~r.is_zero()
        # q - 1 for correcting lanes
        one = Big.one(q.digits.shape[0], q.digits.device)
        minus_one = Big(one.digits, torch.ones_like(one.neg))
        q_corr, q_over = add(q, minus_one)
        q = _clean(Big(torch.where(correction[:, None], q_corr.digits, q.digits),
                       torch.where(correction, q_corr.neg, q.neg)))
        r_corr, r_over = add(r, b)
        r = _clean(Big(torch.where(correction[:, None], r_corr.digits, r.digits),
                       torch.where(correction, r_corr.neg, r.neg)))
        if bool(q_over.any()) or bool(r_over.any()):
            raise MachineFallback("64-digit bound exceeded")
    return q, r


def gcd_abs(a: Big, b: Big, max_steps: int = 160) -> tuple[Big, torch.Tensor, int]:
    """Bounded Euclidean GCD with predicated (both-branch) updates."""
    batch = a.digits.shape[0]
    device = a.digits.device
    x = a.digits
    y = b.digits
    one = Big.one(batch, device).digits
    active = ~_is_zero_digits(y)
    steps = 0
    for _ in range(max_steps):
        if not bool(active.any()):
            break
        y_safe = torch.where(active[:, None], y, one)
        _, rem = _divmod_abs_digits(x, y_safe)
        # Both paths are computed: proceed (y, x % y) and hold (x, y).
        x_new = torch.where(active[:, None], y, x)
        y_new = torch.where(active[:, None], rem, y)
        x, y = x_new, y_new
        active = active & ~_is_zero_digits(y)
        steps += 1
    unresolved = active
    return Big(x, torch.zeros(batch, dtype=torch.bool, device=device)), unresolved, steps


@dataclass
class Rat:
    num: Big
    den: Big  # always positive and nonzero

    @classmethod
    def from_ints(cls, values: list[int], device) -> "Rat":
        return cls(Big.from_ints(values, device),
                   Big.one(len(values), device))

    def is_integer(self) -> torch.Tensor:
        one = Big.one(self.den.digits.shape[0], self.den.digits.device)
        return (self.den.digits == one.digits).all(dim=1)

    def normalize(self) -> "Rat":
        batch = self.den.digits.shape[0]
        device = self.den.digits.device
        one = Big.one(batch, device)
        if bool((self.den.digits == one.digits).all()):
            return self
        g, unresolved, _ = gcd_abs(self.num.abs(), self.den)
        if bool(unresolved.any()):
            raise MachineFallback("gcd did not converge within bound")
        num_q, num_r = divmod_abs(self.num.abs(), g)
        den_q, den_r = divmod_abs(self.den, g)
        if bool((~num_r.is_zero()).any()) or bool((~den_r.is_zero()).any()):
            raise MachineFallback("nonzero reduction remainder")
        if bool(den_q.is_zero().any()):
            raise MachineFallback("zero reduced denominator")
        return Rat(Big(num_q.digits, self.num.neg), den_q)

    def negate(self) -> "Rat":
        return Rat(self.num.negate(), self.den)

    def add(self, other: "Rat") -> "Rat":
        left, overflow_l = mul(self.num, other.den)
        right, overflow_r = mul(other.num, self.den)
        if bool(overflow_l.any()) or bool(overflow_r.any()):
            raise MachineFallback("64-digit bound exceeded")
        num, overflow = add(left, right)
        den, overflow_d = mul(self.den, other.den)
        if bool(overflow.any()) or bool(overflow_d.any()):
            raise MachineFallback("64-digit bound exceeded")
        return Rat(num, den).normalize()

    def sub(self, other: "Rat") -> "Rat":
        return self.add(other.negate())

    def mul(self, other: "Rat") -> "Rat":
        num, overflow_n = mul(self.num, other.num)
        den, overflow_d = mul(self.den, other.den)
        if bool(overflow_n.any()) or bool(overflow_d.any()):
            raise MachineFallback("64-digit bound exceeded")
        return Rat(num, den).normalize()

    def truediv(self, other: "Rat") -> "Rat":
        if bool(other.num.is_zero().any()):
            raise MachineFallback("division by zero")
        num, overflow_n = mul(self.num, other.den)
        den, overflow_d = mul(self.den, other.num.abs())
        if bool(overflow_n.any()) or bool(overflow_d.any()):
            raise MachineFallback("64-digit bound exceeded")
        sign = num.neg ^ other.num.neg
        return Rat(Big(num.digits, sign), den).normalize()

    def _require_integers(self, other: "Rat") -> None:
        if not bool(self.is_integer().all()) or not bool(other.is_integer().all()):
            raise MachineFallback("operation needs integers")

    def floordiv(self, other: "Rat") -> "Rat":
        self._require_integers(other)
        q, _ = divmod_floor(self.num, other.num)
        return Rat(q, Big.one(q.digits.shape[0], q.digits.device))

    def mod(self, other: "Rat") -> "Rat":
        self._require_integers(other)
        _, r = divmod_floor(self.num, other.num)
        return Rat(r, Big.one(r.digits.shape[0], r.digits.device))

    def gcd(self, other: "Rat") -> "Rat":
        self._require_integers(other)
        g, unresolved, _ = gcd_abs(self.num.abs(), other.num.abs())
        if bool(unresolved.any()):
            raise MachineFallback("gcd did not converge within bound")
        return Rat(g, Big.one(g.digits.shape[0], g.digits.device))

    def render(self) -> str:
        nums = self.num.to_ints()
        dens = self.den.to_ints()
        if len(nums) != 1:
            raise ValueError("render needs batch size one")
        if dens[0] <= 0:
            raise MachineFallback("invalid denominator")
        if dens[0] == 1:
            return str(nums[0])
        return f"{nums[0]}/{dens[0]}"
