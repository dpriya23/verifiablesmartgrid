"""Verifiable multidimensional data aggregation for fog-assisted smart grids.

Implementation of Deokar & Arora (IJCNIS):
  * Horner packing of D readings into one scalar
  * additive 2-out-of-2 secret sharing across two non-colluding aggregators
  * Pedersen commitments  C = M*G + r*H  (additively homomorphic)
  * Schnorr signatures with randomised batch verification

Deviations from the paper text (all are security fixes, see README):
  1. Verifiers RECOMPUTE the Schnorr challenge e = H(...) instead of trusting
     the transmitted e (otherwise signatures are trivially forgeable).
  2. Batch verification uses random 128-bit weights delta_i (the paper lists
     delta_i in Table 1 but Eq. 21 omits them; unweighted sums can be cancelled
     by an attacker).
  3. AN1 forwards the per-meter verification vector (C_i, R_i, sigma_i, ...) and
     the CC checks sum(C_i) == C_agg and batch-verifies the meters' signatures,
     which is what gives the CC *individual* meter verifiability (Sec. 3.1).
"""
import hashlib
import secrets
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ecc import G, N, Point, hash_to_point, point_sum, rand_scalar

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def hash_to_scalar(*parts: bytes) -> int:
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(4, "big"))
        h.update(p)
    return int.from_bytes(h.digest(), "big") % N


def i2b(x: int, n: int = 32) -> bytes:
    return int(x).to_bytes(n, "big")


def pack(readings: Sequence[int], xbase: int) -> int:
    """Horner's rule, Eq. (15)-(16): M = (...((m_{D-1})*x + m_{D-2})*x + ...)*x + m_0"""
    acc = 0
    for v in reversed(readings):
        acc = acc * xbase + v
    return acc


def unpack(total: int, D: int, xbase: int) -> List[int]:
    """Eq. (25): Sum_d = floor(S_total / x^d) mod x"""
    return [(total // xbase ** d) % xbase for d in range(D)]


# --------------------------------------------------------------------------- #
# public parameters
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PublicParams:
    H: Point        # second generator, log_G(H) unknown
    D: int          # number of dimensions
    xbase: int      # packing base, > n * m_max
    m_max: int      # max reading per dimension
    n_max: int      # max meters per cluster
    ts_window: int  # allowed clock skew / report age in seconds


def packing_bits(n_max: int, m_max: int) -> int:
    """Smallest b with 2**b > n_max*m_max: one dimension's aggregate (<= n_max*m_max) fits in b bits."""
    return (n_max * m_max).bit_length()


def max_dimensions(n_max: int, m_max: int, q: int = N) -> int:
    """Largest D with x_base**D <= q for x_base = 2**packing_bits(n_max, m_max)  (no wrap-around mod q).
    2**(b*D) <= q  <=>  b*D <= floor(log2 q) = q.bit_length() - 1."""
    return (q.bit_length() - 1) // packing_bits(n_max, m_max)


def setup(D: int, n_max: int, m_max: int, ts_window: int = 300, pow2: bool = True) -> PublicParams:
    """System initialisation (Sec. 5.2).  H from hash-to-curve; packing base chosen so that
         (i)  x_base >= n_max*m_max + 1      (no carry between dimensions), and
         (ii) x_base**D <= q                 (the aggregate never wraps around modulo q).
       pow2=True uses x_base = 2**b, which makes extraction bit shifts and masks."""
    xbase = (1 << packing_bits(n_max, m_max)) if pow2 else n_max * m_max + 1
    if xbase ** D > N:
        raise ValueError(f"x_base^D = 2^{(xbase ** D).bit_length() - 1}.. exceeds q: with n_max={n_max}, m_max={m_max} "
                         f"at most D={max_dimensions(n_max, m_max)} dimensions fit one packed scalar "
                         f"(reduce D / n_max / m_max, split the dimensions over several scalars, or use a larger curve)")
    return PublicParams(hash_to_point(b"smartgrid-pda/pedersen-H"), D, xbase, m_max, n_max, ts_window)


# --------------------------------------------------------------------------- #
# Schnorr (sigma = k + e*sk, verify sigma*G - e*PK == R)
# --------------------------------------------------------------------------- #

def schnorr_challenge(R: Point, PK: Point, msg_parts: Sequence[bytes]) -> int:
    """Single definition of the challenge (paper Eq. 7):  e = H1(R || PK || m),  m = msg_parts."""
    return hash_to_scalar(R.to_bytes(), PK.to_bytes(), *msg_parts)


def schnorr_sign(sk: int, pk: Point, *msg_parts: bytes) -> Tuple[Point, int, int]:
    """Sign m: k <- Z_q*, R = kG, e = H1(R||PK||m), sigma = k + e*sk.  Signature = (R, sigma);
    e is returned only for convenience and is never transmitted or trusted."""
    k = rand_scalar()
    R = k * G
    e = schnorr_challenge(R, pk, msg_parts)
    return R, (k + e * sk) % N, e


def schnorr_verify(pk: Point, R: Point, sigma: int, msg_parts: Sequence[bytes]) -> bool:
    e = schnorr_challenge(R, pk, msg_parts)               # recomputed, never trusted
    return sigma * G - e * pk == R


def schnorr_batch_verify(items: Sequence[Tuple[Point, Point, int, Sequence[bytes]]]) -> bool:
    """items: (pk_i, R_i, sigma_i, msg_parts_i).  Random-weight batch check:
       (sum d_i sigma_i) G + sum (d_i e_i) PK_i - sum d_i R_i == 0"""
    if not items:
        return True
    lhs_scalar = 0
    terms = []
    for pk, R, sigma, parts in items:
        d = secrets.randbits(128) | 1
        e = schnorr_challenge(R, pk, parts)
        lhs_scalar = (lhs_scalar + d * sigma) % N
        terms.append(-((d * e % N) * pk))
        terms.append(-(d * R))
    return (lhs_scalar * G + point_sum(terms)).is_inf()


# --------------------------------------------------------------------------- #
# messages
# --------------------------------------------------------------------------- #

@dataclass
class MeterReport:
    """Tuple {s_ij, rho_ij, C_i, ID_i, TS_i, R_i, sigma_i, e_i} sent to AN_j."""
    meter_id: int
    ts: int
    s: int
    rho: int
    C: Point
    R: Point
    sigma: int
    e: int

    def sig_parts(self) -> Tuple[bytes, ...]:
        return meter_sig_parts(self.C, self.meter_id, self.ts)

    def to_wire(self, include_e: bool = True) -> bytes:
        """Compact wire encoding: s, rho, C, R, sigma, [e], ID(32b), TS(32b).
        `e` is redundant (verifiers recompute it), so include_e=False is the optimised form."""
        out = (i2b(self.s) + i2b(self.rho) + self.C.to_bytes() + self.R.to_bytes() +
               i2b(self.sigma) + (i2b(self.e) if include_e else b"") +
               i2b(self.meter_id, 4) + i2b(self.ts, 4))
        return out


def meter_sig_parts(C: Point, meter_id: int, ts: int) -> Tuple[bytes, ...]:
    return (C.to_bytes(), i2b(meter_id, 8), i2b(ts, 8))      # m_i = C_i || ID_i || TS_i  (challenge e = H1(R||PK||m_i))


@dataclass
class MeterProof:
    """Per-meter verification vector forwarded by AN1 to the CC."""
    meter_id: int
    ts: int
    C: Point
    R: Point
    sigma: int


@dataclass
class AggregateMsg:
    """{S_j, R_j, C_agg, U_active} + AN signature (+ proofs from AN1)."""
    an_index: int
    epoch: int
    S: int
    R: int
    C_agg: Point
    active_bits: bytes
    sig_R: Point = None
    sig_sigma: int = 0
    proofs: Optional[List[MeterProof]] = None

    def body(self) -> Tuple[bytes, ...]:
        return (b"AGG", i2b(self.an_index, 1), i2b(self.epoch, 8), i2b(self.S), i2b(self.R),
                self.C_agg.to_bytes(), self.active_bits)

    def to_wire(self, with_proofs: bool = True) -> bytes:
        """AN -> CC encoding (index 1B, epoch 4B, S, R, C_agg, bit-vector, Schnorr R||sigma)."""
        out = (i2b(self.an_index, 1) + i2b(self.epoch, 4) + i2b(self.S) + i2b(self.R) +
               self.C_agg.to_bytes() + self.active_bits +
               self.sig_R.to_bytes() + i2b(self.sig_sigma))
        if with_proofs and self.proofs:
            for p in self.proofs:
                out += i2b(p.meter_id, 4) + i2b(p.ts, 4) + p.C.to_bytes() + p.R.to_bytes() + i2b(p.sigma)
        return out


def ids_to_bits(active: Sequence[int], ordered_ids: Sequence[int]) -> bytes:
    act = set(active)
    v = 0
    for i, mid in enumerate(ordered_ids):
        if mid in act:
            v |= 1 << i
    return v.to_bytes((len(ordered_ids) + 7) // 8 or 1, "big")


def bits_to_ids(bits: bytes, ordered_ids: Sequence[int]) -> List[int]:
    v = int.from_bytes(bits, "big")
    return [mid for i, mid in enumerate(ordered_ids) if (v >> i) & 1]


# --------------------------------------------------------------------------- #
# entities
# --------------------------------------------------------------------------- #

class SmartMeter:
    def __init__(self, meter_id: int, params: PublicParams):
        self.id, self.params = meter_id, params
        self.sk = rand_scalar()
        self.pk = self.sk * G

    def report(self, readings: Sequence[int], ts: int) -> Tuple[MeterReport, MeterReport]:
        p = self.params
        if len(readings) != p.D:
            raise ValueError(f"expected {p.D} readings")
        if any(not (0 <= v <= p.m_max) for v in readings):
            raise ValueError("reading out of range [0, m_max]")
        M = pack(readings, p.xbase) % N                       # Horner packing
        r = rand_scalar()
        C = M * G + r * p.H                                   # Pedersen commitment, Eq. (17)
        s1 = rand_scalar(); s2 = (M - s1) % N                 # additive shares, Eq. (18)
        rho1 = rand_scalar(); rho2 = (r - rho1) % N           # Eq. (19)
        R, sigma, e = schnorr_sign(self.sk, self.pk, *meter_sig_parts(C, self.id, ts))
        return (MeterReport(self.id, ts, s1, rho1, C, R, sigma, e),
                MeterReport(self.id, ts, s2, rho2, C, R, sigma, e))


class AggregatorNode:
    def __init__(self, index: int, params: PublicParams, meter_pks: Dict[int, Point],
                 ordered_ids: Sequence[int]):
        assert index in (1, 2)
        self.index, self.params = index, params
        self.meter_pks, self.ordered_ids = meter_pks, list(ordered_ids)
        self.sk = rand_scalar()
        self.pk = self.sk * G
        self._seen = set()                                    # (meter_id, ts) replay cache
        self._epochs: Dict[int, dict] = {}                    # epoch -> {"reports", "msg"}

    def standby_copy(self) -> "AggregatorNode":
        """Hot standby run by the same operator: same identity/key, empty caches."""
        c = AggregatorNode(self.index, self.params, self.meter_pks, self.ordered_ids)
        c.sk, c.pk = self.sk, self.pk
        return c

    def _build_msg(self, cand: Sequence[MeterReport], epoch: int, with_proofs: Optional[bool]):
        active = [c.meter_id for c in cand]
        want = (self.index == 1) if with_proofs is None else with_proofs
        msg = AggregateMsg(
            an_index=self.index, epoch=epoch,
            S=sum(c.s for c in cand) % N,                     # Eq. (22)
            R=sum(c.rho for c in cand) % N,
            C_agg=point_sum([c.C for c in cand]),
            active_bits=ids_to_bits(active, self.ordered_ids),
            proofs=[MeterProof(c.meter_id, c.ts, c.C, c.R, c.sigma) for c in cand] if want else None)
        msg.sig_R, msg.sig_sigma, _ = schnorr_sign(self.sk, self.pk, *msg.body())
        return msg

    def resend(self, epoch: int) -> AggregateMsg:
        """Idempotent retransmission of the cached, already-signed epoch message."""
        return self._epochs[epoch]["msg"]

    def proofs_for(self, epoch: int) -> List[MeterProof]:
        """Per-meter verification vector, supplied on demand (optimistic mode / audits)."""
        return [MeterProof(c.meter_id, c.ts, c.C, c.R, c.sigma)
                for c in self._epochs[epoch]["reports"].values()
                if c.meter_id in set(bits_to_ids(self._epochs[epoch]["msg"].active_bits, self.ordered_ids))]

    def reaggregate(self, epoch: int, ids: Sequence[int], with_proofs: Optional[bool] = None
                    ) -> AggregateMsg:
        """Reconciliation: re-aggregate an already-verified subset of the cached reports."""
        cache = self._epochs[epoch]["reports"]
        missing = [i for i in ids if i not in cache]
        if missing:
            raise ValueError(f"AN{self.index} has no verified report from meters {missing}")
        msg = self._build_msg([cache[i] for i in ids], epoch, with_proofs)
        self._epochs[epoch]["msg"] = msg
        return msg

    def aggregate(self, reports: Sequence[MeterReport], now: int, epoch: int,
                  with_proofs: Optional[bool] = None) -> Tuple[AggregateMsg, Dict[int, str]]:
        """Returns (message for CC, {meter_id: rejection reason})."""
        rejected: Dict[int, str] = {}
        cand: List[MeterReport] = []
        for rp in reports:                                    # cheap checks first
            if rp.meter_id not in self.meter_pks:
                rejected[rp.meter_id] = "unknown meter"
            elif abs(now - rp.ts) > self.params.ts_window:
                rejected[rp.meter_id] = "stale/future timestamp"
            elif (rp.meter_id, rp.ts) in self._seen or rp.meter_id in {c.meter_id for c in cand}:
                rejected[rp.meter_id] = "replay/duplicate"
            else:
                cand.append(rp)

        def item(rp):
            return (self.meter_pks[rp.meter_id], rp.R, rp.sigma, rp.sig_parts())

        if not schnorr_batch_verify([item(c) for c in cand]):  # Eq. (21), one batch
            good = []
            for c in cand:                                    # fall back to locate culprits
                if schnorr_verify(*item(c)[0:3], c.sig_parts()):
                    good.append(c)
                else:
                    rejected[c.meter_id] = "bad signature"
            cand = good

        for c in cand:
            self._seen.add((c.meter_id, c.ts))
        msg = self._build_msg(cand, epoch, with_proofs)
        self._epochs[epoch] = {"reports": {c.meter_id: c for c in cand}, "msg": msg}
        return msg, rejected


@dataclass
class CCResult:
    ok: bool
    reason: str = ""
    sums: Optional[List[int]] = None
    active_ids: Optional[List[int]] = None
    code: str = ""                              # machine-readable failure code
    intersection: Optional[List[int]] = None    # set by ACTIVE_SET_MISMATCH
    audited: bool = True                        # False in optimistic mode (no per-meter proofs)


class ControlCenter:
    def __init__(self, params: PublicParams, meter_pks: Dict[int, Point],
                 an_pks: Dict[int, Point], ordered_ids: Sequence[int]):
        self.params, self.meter_pks, self.an_pks = params, meter_pks, an_pks
        self.ordered_ids = list(ordered_ids)
        self._seen_proofs = set()                  # (meter_id, ts) already counted in an accepted epoch
        self._last_epoch = {1: -1, 2: -1}          # highest epoch accepted per AN (strictly increasing)

    def _check_proofs(self, m1: AggregateMsg, active: Sequence[int]) -> Optional[str]:
        """Per-meter checks (batch Schnorr + sum(C_i) == C_agg).  Returns an error or None."""
        if sorted(pr.meter_id for pr in m1.proofs) != sorted(active):
            return "verification vector does not match active set"
        items = [(self.meter_pks[pr.meter_id], pr.R, pr.sigma,
                  meter_sig_parts(pr.C, pr.meter_id, pr.ts)) for pr in m1.proofs]
        if not schnorr_batch_verify(items):
            bad = [pr.meter_id for pr, it in zip(m1.proofs, items) if not schnorr_verify(*it[:3], it[3])]
            return f"meter signature(s) invalid: {bad}"
        if point_sum([pr.C for pr in m1.proofs]) != m1.C_agg:
            return "C_agg is not the sum of the signed meter commitments"
        return None

    def audit(self, m1: AggregateMsg, proofs: List[MeterProof]) -> CCResult:
        """Optimistic mode: verify the per-meter vector later / on a sample of epochs."""
        probe = AggregateMsg(m1.an_index, m1.epoch, m1.S, m1.R, m1.C_agg, m1.active_bits,
                             m1.sig_R, m1.sig_sigma, proofs)
        err = self._check_proofs(probe, bits_to_ids(m1.active_bits, self.ordered_ids))
        return CCResult(err is None, err or "audit ok", code="" if err is None else "AUDIT_FAILED")

    def process(self, m1: AggregateMsg, m2: AggregateMsg, strict: bool = True,
                now: Optional[int] = None) -> CCResult:
        """strict=True: per-meter proofs from AN1 are mandatory (full verifiability).
           strict=False (optimistic): proofs may be absent; result.audited tells which.
           now: CC clock; when given, every per-meter timestamp must lie in the freshness window."""
        p = self.params
        # 1. aggregator authentication
        for m in (m1, m2):
            if m.sig_R is None or not schnorr_verify(self.an_pks[m.an_index], m.sig_R,
                                                     m.sig_sigma, m.body()):
                return CCResult(False, f"AN{m.an_index} signature invalid", code="BAD_AN_SIG")
        for m in (m1, m2):                                   # replayed AN message?
            if m.epoch <= self._last_epoch[m.an_index]:
                return CCResult(False, f"stale epoch {m.epoch} from AN{m.an_index} (replay)", code="STALE_EPOCH")
        # 2. both ANs must describe the same round / active set / commitment sum
        if m1.epoch != m2.epoch:
            return CCResult(False, "epoch mismatch", code="EPOCH_MISMATCH")
        if m1.active_bits != m2.active_bits:
            inter = sorted(set(bits_to_ids(m1.active_bits, self.ordered_ids)) &
                           set(bits_to_ids(m2.active_bits, self.ordered_ids)))
            return CCResult(False, "AN1/AN2 disagree on active meter set",
                            code="ACTIVE_SET_MISMATCH", intersection=inter)
        if m1.C_agg != m2.C_agg:
            return CCResult(False, "AN1/AN2 disagree on C_agg", code="CAGG_MISMATCH")
        active = bits_to_ids(m1.active_bits, self.ordered_ids)

        # 3. individual-meter verification via AN1's forwarded verification vector
        audited = True
        if m1.proofs is None:
            if strict:
                return CCResult(False, "missing per-meter verification vector", code="NO_PROOFS")
            audited = False
        else:
            for pr in m1.proofs:                             # freshness / replay of per-meter reports
                if (pr.meter_id, pr.ts) in self._seen_proofs:
                    return CCResult(False, f"meter {pr.meter_id} report ts={pr.ts} already counted", code="REPLAYED_PROOF")
                if now is not None and abs(now - pr.ts) > p.ts_window:
                    return CCResult(False, f"stale report from meter {pr.meter_id}", code="STALE_PROOF")
            err = self._check_proofs(m1, active)
            if err:
                return CCResult(False, err, code="BAD_PROOFS")

        # 4. aggregate correctness, Eq. (24): (S1+S2)G + (R1+R2)H == C_agg
        S_total = (m1.S + m2.S) % N
        R_total = (m1.R + m2.R) % N
        if S_total * G + R_total * p.H != m1.C_agg:
            return CCResult(False, "Pedersen commitment check failed (aggregate tampered)",
                            code="PEDERSEN_FAIL")

        # 5. extract per-dimension sums, Eq. (25); commit replay state only on success
        for m in (m1, m2):
            self._last_epoch[m.an_index] = m.epoch
        if m1.proofs is not None:
            self._seen_proofs.update((pr.meter_id, pr.ts) for pr in m1.proofs)
        return CCResult(True, "ok", unpack(S_total, p.D, p.xbase), active, audited=audited)
