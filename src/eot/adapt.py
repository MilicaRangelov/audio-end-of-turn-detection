"""Speaker-adaptive thresholds for the staged rule, learned from implicit feedback.

The calibrated thresholds are set on corpora; a live speaker pauses differently,
so the thresholds of the staged rule follow what the user does.

Version 2 (2026-11-13). Version 1 moved a threshold by a fixed step per event
(+0.05 per cut-in, -0.025 per late answer). With the combined model it ran
away, 0.6/0.3 -> 0.95/0.85 in two sessions: it kept stepping up even when the
step could not change the decision (cut-ins at P 0.85-0.92 against a threshold
of 0.6), and with steps of +2 : -1 it can only climb for a speaker who often
goes on talking. Version 2 instead keeps every judged decision as an
observation (check, P, finished?) and sets each check's threshold to the value
that would have made the fewest weighted errors on them:

    cost(thr) = CUTIN_COST * #(not finished, P >= thr) + #(finished, P < thr)

shrunk towards the starting threshold (the prior) while there are few
observations:  thr = prior + (best - prior) * n / (n + PRIOR_N).
A threshold only moves if moving it really separates this speaker's ends
from their pauses.

How a decision is judged (implicit feedback, per check that called the model):
    end_of_turn by check k, user silent for CUTIN_S        -> finished (right)
    end_of_turn by check k, user speaks again within CUTIN_S:
        speech starts within REACT_S of the decision, or it
        becomes a barge-in (the user keeps talking)          -> NOT finished (cut-in)
        a later short utterance while the bot talks          -> not judged: it may be
                                                                a reaction to the bot
        only a lone short sound ("noise")                    -> ignored, keep waiting
    hold at check k, then speech resumes                     -> not finished (right)
    hold at check k, then the turn ends and the user is
        silent for CUTIN_S                                   -> finished (late)
The bot starts talking right after the decision, and nobody reacts to a voice
in less than ~0.25 s, so speech starting within REACT_S is the user going on
with their turn, not an answer to the bot.

Fallback: a turn ended by the fallback after which the user went on at once ->
fallback 0.1 s later (unchanged from version 1).
w key: on an end_of_turn -> a not-finished observation; on a hold -> finished.

Profile (per model): current stages, fallback, the prior and up to MAX_OBS
observations, so learning continues across sessions. A version-1 entry (no
observations) is read with its saved stages as the prior.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eot.config import SAMPLE_RATE

CUTIN_S = 0.6          # user speaks again within this after an end -> the end is judged
REACT_S = 0.25         # speech starting this soon after the decision cannot be a reaction to the bot
CUTIN_COST = 2.0       # a cut-in is the worse error (talking over the user)
PRIOR_N = 10.0         # observations needed before the data counts as much as the prior
MAX_OBS = 300
LO, HI = 0.15, 0.95
GRID = np.round(np.arange(LO, HI + 1e-9, 0.01), 2)
FALLBACK_STEP, FALLBACK_MAX, FALLBACK_MIN = 0.1, 2.0, 1.0
CONFIRM = {"barge_in", "backchannel", "hold", "end_of_turn", "resume"}


def best_threshold(p: np.ndarray, finished: np.ndarray, prior: float) -> float:
    """Grid threshold with the lowest weighted error; ties -> closest to the prior."""
    if p.size == 0:
        return prior
    cut = (p[None, :] >= GRID[:, None]) & ~finished[None, :]
    late = (p[None, :] < GRID[:, None]) & finished[None, :]
    cost = CUTIN_COST * cut.sum(1) + late.sum(1)
    cand = GRID[cost == cost.min()]
    return float(cand[np.argmin(np.abs(cand - prior))])


class ThresholdAdapter:
    def __init__(self, detector, profile: Path | None = None, key: str = "default"):
        self.det = detector
        self.profile, self.key = profile, key
        self.prior = [t for _, t in self.det.stages]
        self.obs: list[tuple[int, float, bool]] = []      # (check index, P, finished)
        self.pending: dict | None = None                   # the last end_of_turn, not judged yet
        self.holds: list[tuple[int, float]] = []           # holds of the current turn
        self.changes: list[str] = []
        if profile and profile.exists():
            saved = json.loads(profile.read_text(encoding="utf-8")).get(key)
            if saved:
                self.det.stages = [(int(round(d * SAMPLE_RATE)), t) for d, t in saved["stages"]]
                self.det.staged_fallback = int(round(saved["fallback_s"] * SAMPLE_RATE))
                self.prior = list(saved.get("prior") or [t for _, t in saved["stages"]])
                self.obs = [(int(k), float(p), bool(f)) for k, p, f in saved.get("obs", [])]
                self.prior = (self.prior + [t for _, t in self.det.stages])[: len(self.det.stages)]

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

    # -- learning

    def _observe(self, items: list[tuple[int, float]], finished: bool, why: str) -> str:
        if not items:
            return ""
        self.obs.extend((k, p, finished) for k, p in items)
        self.obs = self.obs[-MAX_OBS:]
        return self._refit(why)

    def _refit(self, why: str) -> str:
        msgs = []
        for k, (d, old) in enumerate(self.det.stages):
            rows = [(p, f) for kk, p, f in self.obs if kk == k]
            n = len(rows)
            if not n:
                continue
            p = np.array([r[0] for r in rows])
            fin = np.array([r[1] for r in rows], dtype=bool)
            best = best_threshold(p, fin, self.prior[k])
            new = round(min(HI, max(LO, self.prior[k] + (best - self.prior[k]) * n / (n + PRIOR_N))), 2)
            if abs(new - old) < 0.005:
                continue
            self.det.stages[k] = (d, new)
            cuts = int(((p >= new) & ~fin).sum())
            lates = int(((p < new) & fin).sum())
            msgs.append(f"adapt: {why} -> {d / SAMPLE_RATE:g} s check {old:.2f} -> {new:.2f} "
                        f"({n} decisions; at the new value {cuts} cut-ins, {lates} late)")
        self.changes.extend(msgs)
        return "\n".join(msgs)

    def _move_fallback(self, delta: float, why: str) -> str:
        old = self.det.staged_fallback / SAMPLE_RATE
        new = min(FALLBACK_MAX, max(FALLBACK_MIN, old + delta))
        if new == old or new * SAMPLE_RATE <= self.det.stages[-1][0]:
            return ""
        self.det.staged_fallback = int(round(new * SAMPLE_RATE))
        msg = f"adapt: {why} -> fallback {old:.1f} s -> {new:.1f} s"
        self.changes.append(msg)
        return msg

    def _judge_cutin(self) -> str:
        """The user went on after the pending end: their turn was not finished."""
        pend, self.pending = self.pending, None
        if pend["k"] is None:
            return self._move_fallback(FALLBACK_STEP, "fallback cut you off")
        return self._observe(pend["holds"] + [(pend["k"], pend["p"])], False, "cut you off")

    # -- feedback

    def on_event(self, d: dict) -> str:
        """Feed every detector event (as dict). Returns a message when something changed."""
        if not self.active:
            self.pending, self.holds = None, []
            return ""
        kind, t = d["type"], d["t"]
        pend = self.pending

        # A restart after an end is waiting for what it turns into.
        if pend is not None and pend.get("restart") is not None:
            if kind == "noise":
                pend["restart"] = None          # a lone sound: still waiting for the user
                return ""
            if kind == "barge_in":
                return self._judge_cutin()      # the user kept talking over the bot
            if kind in CONFIRM:
                if pend["restart"] - pend["t"] <= REACT_S:
                    return self._judge_cutin()
                self.pending = None             # short and late: maybe a reaction to the bot - not judged
                if kind == "hold":
                    self.holds = [(self._check_index(d.get("reason", "")), d["p"])]
                return ""

        if kind == "end_of_turn":
            holds, self.holds = self.holds, []
            if d["reason"] == "fallback":
                self.pending = {"k": None, "p": None, "t": t, "holds": holds, "restart": None}
            elif d["reason"].startswith("eot"):
                self.pending = {"k": self._check_index(d["reason"]), "p": d["p"], "t": t,
                                "holds": holds, "restart": None}
            return ""
        if kind == "hold" and d.get("p") is not None:
            self.holds.append((self._check_index(d.get("reason", "")), d["p"]))
            return ""
        if kind == "resume":
            holds, self.holds = self.holds, []
            return self._observe(holds, False, "held correctly") if holds else ""
        if kind == "speech_start" and pend is not None:
            if t - pend["t"] <= CUTIN_S:
                pend["restart"] = t
            return ""
        return ""

    def tick(self, now_s: float) -> str:
        """Call regularly: resolves a pending end once CUTIN_S passed in silence."""
        pend = self.pending
        if not pend or pend.get("restart") is not None or now_s - pend["t"] <= CUTIN_S:
            return ""
        self.pending = None
        if pend["k"] is None:  # fallback end and the user had finished: the holds were late
            return self._observe(pend["holds"], True, "you had finished, bot waited")
        return self._observe(pend["holds"] + [(pend["k"], pend["p"])], True, "turn end confirmed")

    def on_wrong(self, d: dict) -> str:
        """The user pressed w on decision d."""
        if not self.active:
            return ""
        if d["type"] == "end_of_turn" and d["reason"].startswith("eot"):
            if self.pending and self.pending["t"] == d["t"]:
                self.pending = None
            return self._observe([(self._check_index(d["reason"]), d["p"])], False, "marked cut-in")
        if d["type"] == "hold" and d.get("p") is not None:
            item = (self._check_index(d.get("reason", "")), d["p"])
            if item in self.holds:
                self.holds.remove(item)
            return self._observe([item], True, "marked: you had finished")
        return ""

    def save(self) -> None:
        if not self.profile:
            return
        data = json.loads(self.profile.read_text(encoding="utf-8")) if self.profile.exists() else {}
        data[self.key] = {"version": 2,
                          "stages": [(d / SAMPLE_RATE, t) for d, t in self.det.stages],
                          "fallback_s": self.det.staged_fallback / SAMPLE_RATE,
                          "prior": self.prior,
                          "obs": [[k, round(p, 4), f] for k, p, f in self.obs]}
        self.profile.parent.mkdir(parents=True, exist_ok=True)
        self.profile.write_text(json.dumps(data, indent=2), encoding="utf-8")
