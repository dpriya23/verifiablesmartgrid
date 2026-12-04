"""Epoch coordinator: dual-aggregator synchronisation and degradation handling.

Implements the failure table from the reviewer response:
  * AN->CC message lost/late      -> CC asks for a resend; the AN returns its cached, signed message
  * active sets differ            -> CC computes the intersection, both ANs re-aggregate from cache
  * AN unresponsive               -> fail over to a hot standby (same key, meters re-send) or mark the
                                     epoch PENDING
  * POLICY: the CC never decodes from a single AN (that would void the non-collusion guarantee).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from scheme import (AggregateMsg, AggregatorNode, CCResult, ControlCenter, MeterReport)


@dataclass
class Faults:
    lose_packets: Dict[int, Set[int]] = field(default_factory=dict)  # AN idx -> meter ids never received
    an_down: Set[int] = field(default_factory=set)                   # primary AN idx that never answers
    drop_msgs: Dict[int, int] = field(default_factory=dict)          # AN idx -> # AN->CC messages lost


@dataclass
class EpochOutcome:
    ok: bool
    pending: bool
    result: Optional[CCResult]
    round_trips: int                 # extra CC<->AN round trips beyond the normal single exchange
    events: List[str]


class Coordinator:
    def __init__(self, cc: ControlCenter, an1: AggregatorNode, an2: AggregatorNode,
                 standby: bool = True, max_retries: int = 2, min_active: int = 1):
        self.cc = cc
        self.primary = {1: an1, 2: an2}
        self.standby = {j: a.standby_copy() for j, a in self.primary.items()} if standby else {}
        self.max_retries, self.min_active = max_retries, min_active

    def run_epoch(self, epoch: int, now: int,
                  reports1: Sequence[MeterReport], reports2: Sequence[MeterReport],
                  faults: Optional[Faults] = None, optimistic: bool = False) -> EpochOutcome:
        faults = faults or Faults()
        reps = {1: list(reports1), 2: list(reports2)}
        serving: Dict[int, AggregatorNode] = {}
        msgs: Dict[int, AggregateMsg] = {}
        events: List[str] = []
        rt = 0

        def proofs_flag(j):                       # AN1 forwards proofs unless optimistic
            return (j == 1) and not optimistic

        for j in (1, 2):
            an = self.primary[j]
            if j in faults.an_down:
                events.append(f"AN{j} unresponsive")
                continue
            kept = [r for r in reps[j] if r.meter_id not in faults.lose_packets.get(j, set())]
            if len(kept) != len(reps[j]):
                events.append(f"AN{j} did not receive {len(reps[j]) - len(kept)} meter packet(s)")
            msgs[j], _ = an.aggregate(kept, now, epoch, with_proofs=proofs_flag(j))
            serving[j] = an
            tries = 0
            while faults.drop_msgs.get(j, 0) > 0:             # AN->CC message lost
                faults.drop_msgs[j] -= 1
                if tries >= self.max_retries:
                    events.append(f"AN{j} message lost {tries + 1}x, giving up on primary")
                    msgs.pop(j); serving.pop(j)
                    break
                tries += 1; rt += 1
                events.append(f"AN{j} message lost, CC requests resend ({tries})")
                msgs[j] = an.resend(epoch)                    # idempotent: same signed message

        for j in (1, 2):                                      # failover for unresponsive ANs
            if j in msgs:
                continue
            sb = self.standby.get(j)
            if sb is None:
                events.append(f"AN{j} unavailable and no standby: epoch PENDING (no single-AN decode)")
                return EpochOutcome(False, True, None, rt, events)
            events.append(f"failover to standby AN{j}: meters re-send cached shares")
            msgs[j], _ = sb.aggregate(reps[j], now, epoch, with_proofs=proofs_flag(j))
            serving[j] = sb; rt += 1

        res = self.cc.process(msgs[1], msgs[2], strict=not optimistic, now=now)
        if res.code == "ACTIVE_SET_MISMATCH":                 # reconciliation round
            inter = res.intersection or []
            events.append(f"active sets differ; reconciling on intersection of {len(inter)} meters")
            if len(inter) < self.min_active:
                events.append("intersection below minimum: epoch PENDING")
                return EpochOutcome(False, True, res, rt, events)
            for j in (1, 2):
                msgs[j] = serving[j].reaggregate(epoch, inter, with_proofs=proofs_flag(j))
            rt += 1
            res = self.cc.process(msgs[1], msgs[2], strict=not optimistic, now=now)
        return EpochOutcome(res.ok, False, res, rt, events)
