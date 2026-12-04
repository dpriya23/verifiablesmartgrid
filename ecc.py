"""Minimal pure-Python elliptic-curve group (secp256k1, additive notation).

No third-party dependencies.  Educational / research code: NOT constant-time,
do not use to protect real data.
"""
import hashlib
import secrets

P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

_INF = (0, 1, 0)  # Jacobian point at infinity (Z == 0)


def _jdouble(p):
    X, Y, Z = p
    if Z == 0 or Y == 0:
        return _INF
    S = 4 * X * Y * Y % P
    M = 3 * X * X % P
    X3 = (M * M - 2 * S) % P
    Y3 = (M * (S - X3) - 8 * pow(Y, 4, P)) % P
    return (X3, Y3, 2 * Y * Z % P)


def _jadd(p1, p2):
    X1, Y1, Z1 = p1
    X2, Y2, Z2 = p2
    if Z1 == 0:
        return p2
    if Z2 == 0:
        return p1
    Z1Z1, Z2Z2 = Z1 * Z1 % P, Z2 * Z2 % P
    U1, U2 = X1 * Z2Z2 % P, X2 * Z1Z1 % P
    S1, S2 = Y1 * Z2 * Z2Z2 % P, Y2 * Z1 * Z1Z1 % P
    if U1 == U2:
        return _jdouble(p1) if S1 == S2 else _INF
    Hh, R = (U2 - U1) % P, (S2 - S1) % P
    H2 = Hh * Hh % P
    H3 = Hh * H2 % P
    V = U1 * H2 % P
    X3 = (R * R - H3 - 2 * V) % P
    Y3 = (R * (V - X3) - S1 * H3) % P
    return (X3, Y3, Hh * Z1 * Z2 % P)


class Point:
    """Affine curve point; (None, None) is the point at infinity."""
    __slots__ = ("x", "y")

    def __init__(self, x=None, y=None):
        self.x, self.y = x, y

    # -- conversions
    @staticmethod
    def _from_j(j):
        X, Y, Z = j
        if Z == 0:
            return Point()
        zi = pow(Z, -1, P)
        zi2 = zi * zi % P
        return Point(X * zi2 % P, Y * zi2 * zi % P)

    def _to_j(self):
        return _INF if self.is_inf() else (self.x, self.y, 1)

    def is_inf(self):
        return self.x is None

    # -- group law
    def __add__(self, other):
        return Point._from_j(_jadd(self._to_j(), other._to_j()))

    def __neg__(self):
        return Point() if self.is_inf() else Point(self.x, (-self.y) % P)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, k):
        k %= N
        acc, addend = _INF, self._to_j()
        while k:
            if k & 1:
                acc = _jadd(acc, addend)
            addend = _jdouble(addend)
            k >>= 1
        return Point._from_j(acc)

    __rmul__ = __mul__

    def __eq__(self, other):
        return isinstance(other, Point) and self.x == other.x and self.y == other.y

    def __hash__(self):
        return hash((self.x, self.y))

    def on_curve(self):
        return self.is_inf() or (self.y * self.y - self.x ** 3 - 7) % P == 0

    def to_bytes(self):
        """33-byte compressed encoding (264 bits, matching the paper's |G|)."""
        if self.is_inf():
            return b"\x00" * 33
        return bytes([2 + (self.y & 1)]) + self.x.to_bytes(32, "big")


G = Point(_GX, _GY)
INF = Point()


def point_sum(points):
    acc = _INF
    for p in points:
        acc = _jadd(acc, p._to_j())
    return Point._from_j(acc)


def hash_to_point(seed: bytes) -> Point:
    """Try-and-increment hash-to-curve.  Nobody knows log_G of the result,
    which is exactly what the Pedersen commitment needs for H."""
    ctr = 0
    while True:
        x = int.from_bytes(hashlib.sha256(seed + ctr.to_bytes(4, "big")).digest(), "big") % P
        y2 = (pow(x, 3, P) + 7) % P
        y = pow(y2, (P + 1) // 4, P)
        if y * y % P == y2:
            return Point(x, y if y % 2 == 0 else P - y)
        ctr += 1


def rand_scalar() -> int:
    return secrets.randbelow(N - 1) + 1
