"""AMI Meeting Corpus (CC BY 4.0): real English conversation with word-level timing.

Why: the 2026-11-08 tests showed the model is weakest on real conversation
(Krisp AUC 0.75 vs smart-turn 0.87) and that Scicom's appended terminal silence
taught a "quiet tail = end" shortcut. AMI has neither problem: the silence after
speech is real recorded silence for ends and pauses alike.

Labels from the manual word alignment (annotations/words/<meeting>.<agent>.words.xml),
following the same rule as Krisp and eot.windows (window ends DECISION_DELAY_S
after speech stops):

    end   (1)  speaker k stops; nobody speaks in the next DECISION_DELAY_S; the next
               speech is another speaker with a substantial turn (> BACKCHANNEL_WORDS
               words, or k does not resume within BACKCHANNEL_RESUME_S)
    pause (0)  speaker k stops and resumes after a silence of DECISION_DELAY_S ..
               MAX_INTERIOR_PAUSE_S with nobody else speaking in between
    skipped    another speaker was already talking at the cut; the other speaker only
               backchannels ("yeah", "mm-hmm") and k resumes - neither a clean end
               nor a clean pause; k makes a vocal sound (laugh, cough) inside the cut

The window holds only the current turn of speaker k, from the start of the turn,
zero-padded in front (eot.audio.fit_window) - the same view as Scicom windows and
the turn-only runtime. Audio is k's own headset channel.

Partition: the official AMI "full-corpus-ASR" partition
(https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml).
"""

from __future__ import annotations

import collections
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from eot.config import DECISION_DELAY_S
from eot.windows import MAX_INTERIOR_PAUSE_S

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "ami"
ANNOTATIONS = ROOT / "annotations"
AUDIO = ROOT / "audio"
URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Headset-{ch}.wav"

BACKCHANNEL_WORDS = 2
BACKCHANNEL_RESUME_S = 3.0
TURN_MARGIN_S = 0.1  # audio kept before the first word of the turn

# full-corpus-ASR partition; series without a letter mean all its meetings
_PART = {
    "train": "ES2002 ES2003 ES2005 ES2006 ES2007 ES2008 ES2009 ES2010 ES2012 ES2013 ES2014 ES2015 ES2016 "
             "IS1000 IS1001 IS1002 IS1003 IS1004 IS1005 IS1006 IS1007 TS3005 TS3006 TS3007 TS3008 TS3009 "
             "TS3010 TS3011 TS3012 EN2001 EN2003 EN2004a EN2005a EN2006 EN2009 IN1001 IN1002 IN1005 IN1007 "
             "IN1008 IN1009 IN1012 IN1013 IN1014 IN1016",
    "dev": "ES2011 IS1008 TS3004 IB4001 IB4002 IB4003 IB4004 IB4010 IB4011",
    "eval": "ES2004 IS1009 TS3003 EN2002",
}
_EXCLUDE = {"IS1002a", "IS1005d"}  # "IS1002 (no a)", "IS1005 (no d)" in the official list


def split_of(meeting: str) -> str | None:
    if meeting in _EXCLUDE:
        return None
    for split, ids in _PART.items():
        for i in ids.split():
            if meeting == i or (len(i) == 6 and meeting[:6] == i):
                return split
    return None


@dataclass(frozen=True)
class Speaker:
    meeting: str
    agent: str      # A..E, as in the words file names
    channel: int    # Headset-<channel>.wav
    global_name: str


def speakers() -> list[Speaker]:
    text = (ANNOTATIONS / "corpusResources" / "meetings.xml").read_text(encoding="iso-8859-1")
    out = []
    for m in re.finditer(r'<meeting [^>]*observation="([^"]+)"(.*?)</meeting>', text, re.S):
        for s in re.finditer(r'<speaker [^>]*?channel="(\d+)"[^>]*?nxt_agent="(\w)"[^>]*?global_name="([^"]+)"', m.group(2)):
            out.append(Speaker(m.group(1), s.group(2), int(s.group(1)), s.group(3)))
    return out


@dataclass(frozen=True)
class AmiWindow:
    meeting: str
    agent: str
    label: int          # 1 end, 0 pause
    kind: str           # "shift" or "hold"
    turn_start_s: float
    speech_end_s: float
    pause_s: float      # silence until the next speech (anyone)
    word_index: int     # index of the last word before the cut, in k's word list


def _read(meeting: str, agent: str):
    f = ANNOTATIONS / "words" / f"{meeting}.{agent}.words.xml"
    words, sounds = [], []
    if not f.exists():
        return words, sounds
    for el in ET.parse(f).getroot():
        tag = el.tag.split("}")[-1]
        try:
            s, e = float(el.get("starttime")), float(el.get("endtime"))
        except (TypeError, ValueError):
            continue
        if e <= s:
            continue
        if tag == "w" and el.get("punc") != "true":
            words.append((s, e))
        elif tag == "vocalsound":
            sounds.append((s, e))
    return words, sounds


def derive(meeting: str, agents: list[str], delay: float = DECISION_DELAY_S,
           max_pause: float = MAX_INTERIOR_PAUSE_S) -> tuple[list[AmiWindow], collections.Counter]:
    """All end/pause windows of one meeting, plus counts of what was skipped and why."""
    words = {a: _read(meeting, a) for a in agents}
    skipped = collections.Counter()
    out: list[AmiWindow] = []
    for k in agents:
        mine, my_sounds = words[k]
        others = sorted((s, e, a) for a in agents if a != k for s, e in words[a][0])
        # substantial stretches of other speakers (more than a backchannel), for turn starts
        for i in range(len(mine)):
            e1 = mine[i][1]
            nxt_mine = mine[i + 1][0] if i + 1 < len(mine) else None
            if any(s < e1 + delay and e > e1 for s, e in my_sounds):
                skipped["vocal sound in cut"] += 1
                continue
            if any(s < e1 + delay and e > e1 for s, e, _ in others):
                skipped["someone speaking at cut"] += 1
                continue
            nxt_other = next(((s, e, a) for s, e, a in others if s >= e1), None)
            if nxt_mine is not None and (nxt_other is None or nxt_mine <= nxt_other[0]):
                gap = nxt_mine - e1                       # k resumes first: candidate pause
                if gap < delay:
                    continue                              # no decision would happen
                if gap > max_pause:
                    skipped["pause longer than max"] += 1
                    continue
                label, kind, pause = 0, "hold", gap
            elif nxt_other is not None:
                pause = nxt_other[0] - e1                 # someone else speaks next
                # backchannel: few words from others, then k resumes soon
                if nxt_mine is not None and nxt_mine - e1 < BACKCHANNEL_RESUME_S:
                    between = [w for w in others if e1 <= w[0] < nxt_mine]
                    if len(between) <= BACKCHANNEL_WORDS:
                        skipped["backchannel then resume"] += 1
                        continue
                label, kind = 1, "shift"
            else:
                skipped["end of meeting"] += 1
                continue
            # turn start: walk back while k keeps the floor (only backchannels from others)
            j = i
            while j > 0:
                gap_s, gap_e = mine[j - 1][1], mine[j][0]
                inside = [w for w in others if w[0] < gap_e and w[1] > gap_s]
                if len(inside) > BACKCHANNEL_WORDS or gap_e - gap_s > max_pause:
                    break
                j -= 1
            out.append(AmiWindow(meeting, k, label, kind, max(0.0, mine[j][0] - TURN_MARGIN_S), e1, pause, i))
    return out, skipped
