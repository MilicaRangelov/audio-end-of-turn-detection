"""Speaker-adaptive thresholds for the staged rule, learned from implicit feedback.

The calibrated thresholds are set on corpora; a live speaker pauses differently.
Live sessions (2026-10-17, gate-augmented model) showed most cut-ins came from
the second check: the longer the silence, the higher P rises, and a fixed 0.3
at 0.5 s ended the "slightly longer" pauses of this speaker. Instead of
hand-tuning, the thresholds follow what the user does:

    cut-in   the turn was ended by check k and the user speaks again within
             CUTIN_S -> check k's threshold goes up by STEP
    slow     the turn ended only by the fallback and the user did NOT go on ->
             they had finished and the bot waited too long -> the last check's
             threshold goes down by STEP / 2
    fallback cut-in  the fallback ended the turn and the user went on at once ->
             the fallback moves 0.1 s later
    w key    on an end_of_turn: as a cut-in; on a hold: as "too slow" for the
             check that held

Asymmetric steps on purpose: a cut-in is the worse error (talking over the
user), a late answer only costs time. Thresholds stay in [LO, HI], the
fallback in [1.0, 2.0] s. Only active while the rule is "staged".
"""

from __future__ import annotations

import json
from pathlib import Path

from eot.config import SAMPLE_RATE

CUTIN_S = 0.6
STEP = 0.05
LO, HI = 0.15, 0.95
FALLBACK_STEP, FALLBACK_MAX, FALLBACK_MIN = 0.1, 2.0, 1.0


class ThresholdAdapter:
    def __init__(self, detector, profile: Path | None = None, key: str = "default"):
        self.det = detector
        self.profile, self.key = profile, key
        self.pending: tuple[str, int, float] | None = None  # (reason, check index, t)
        self.changes: list[str] = []
        if profile and profile.exists():
            saved = json.loads(profile.read_text(encoding="utf-8")).get(key)
            if saved:
                self.det.stages = [(int(round(d * SAMPLE_RATE)), t) for d, t in saved["stages"]]
                self.det.staged_fallback = int(round(saved["fallback_s"] * SAMPLE_RATE))

    # -- state

    @property
    def active(self) -> bool:
        return self.det.endpoint == "staged"

    def describe(self) -> str:
        checks = " ".join(f"{d / SAMPLE_RATE:g}s:{t:.2f}" for d, t in self.det.stages)
        return f"{checks}  fallback {self.det.staged_fallback / SAMPLE_RATE:.1f}s"

    def _check_index(self, reason: str) -> int:
        """'eot' / '' -> 0; 'eot@0.5s' / 'check@0.5s' -> the check with that delay."""
        if "@" not in reason:
            return 0
        delay = float(reason.split("@")[1].rstrip("s"))
        return min(range(len(self.det.stages)), key=lambda k: abs(self.det.stages[k][0] / SAMPLE_RATE - delay))

    def _move(self, k: int, delta: float, why: str) -> str:
        d, t = self.det.stages[k]
        new = min(HI, max(LO, t + delta))
        if new == t:
            return ""
        self.det.stages[k] = (d, new)
        msg = f"adapt: {why} -> threshold at {d / SAMPLE_RATE:g} s {t:.2f} -> {new:.2f}"
        self.changes.append(msg)
        return msg

    def _move_fallback(self, delta: float, why: str) -> str:
        old = self.det.staged_fallback / SAMPLE_RATE
        new = min(FALLBACK_MAX, max(FALLBACK_MIN, old + delta))
        if new == old or new * SAMPLE_RATE <= self.det.stages[-1][0]:
            return ""
        self.det.staged_fallback = int(round(new * SAMPLE_RATE))
        msg = f"adapt: {why} -> fallback {old:.1f} s -> {new:.1f} s"
        self.changes.append(msg)
        return msg

    # -- feedback

    def on_event(self, d: dict) -> str:
        """Feed every detector event (as dict). Returns a message when something changed."""
        if not self.active:
            self.pending = None
            return ""
        kind, t = d["type"], d["t"]
        if kind == "end_of_turn":
            if d["reason"] == "fallback":
                self.pending = ("fallback", len(self.det.stages) - 1, t)
            elif d["reason"].startswith("eot"):
                self.pending = ("eot", self._check_index(d["reason"]), t)
            return ""
        if kind in ("speech_start", "resume") and self.pending:
            reason, k, t_end = self.pending
            self.pending = None
            if t - t_end <= CUTIN_S:
                if reason == "eot":
                    return self._move(k, STEP, "cut you off")
                return self._move_fallback(FALLBACK_STEP, "fallback cut you off")
        return ""

    def tick(self, now_s: float) -> str:
        """Call regularly: resolves a pending end once CUTIN_S passed in silence."""
        if not self.pending or now_s - self.pending[2] <= CUTIN_S:
            return ""
        reason, k, _ = self.pending
        self.pending = None
        if reason == "fallback":
            return self._move(len(self.det.stages) - 1, -STEP / 2, "you had finished, bot waited for the fallback")
        return ""

    def on_wrong(self, d: dict) -> str:
        """The user pressed w on decision d."""
        if not self.active:
            return ""
        if d["type"] == "end_of_turn" and d["reason"].startswith("eot"):
            if self.pending and self.pending[2] == d["t"]:
                self.pending = None
            return self._move(self._check_index(d["reason"]), STEP, "marked cut-in")
        if d["type"] == "hold" and d.get("p") is not None:
            return self._move(self._check_index(d["reason"]), -STEP / 2, "marked: you had finished")
        return ""

    def save(self) -> None:
        if not self.profile:
            return
        data = json.loads(self.profile.read_text(encoding="utf-8")) if self.profile.exists() else {}
        data[self.key] = {"stages": [(d / SAMPLE_RATE, t) for d, t in self.det.stages],
                          "fallback_s": self.det.staged_fallback / SAMPLE_RATE}
        self.profile.parent.mkdir(parents=True, exist_ok=True)
        self.profile.write_text(json.dumps(data, indent=2), encoding="utf-8")
