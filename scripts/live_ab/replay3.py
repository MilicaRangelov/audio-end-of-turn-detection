"""Replay a live session; the session's model drives decisions, other models score the same windows."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path.cwd(); sys.path.insert(0, str(REPO / "src"))
from eot.audio import decode
from eot.config import SAMPLE_RATE
from eot.runtime import EotScorer, TurnDetector
CHUNK = SAMPLE_RATE // 50
MODELS = {"pauc": "runs/pauc-seed2/onnx/eot-int8.onnx", "combo": "runs/combo-seed2/onnx/eot-int8.onnx",
          "smart-turn": "data/raw/smart-turn-v3/smart-turn-v3.2-cpu.onnx",
          "base": "runs/base-seed1/onnx/eot-int8.onnx"}

class Multi:
    def __init__(self, drive):
        self.s = {k: EotScorer(v, threads=2) for k, v in MODELS.items()}
        self.drive = drive; self.threshold = self.s[drive].threshold; self.calls = []
        self.calibration = self.s[drive].calibration; self.pre_roll_s = self.s[drive].pre_roll_s
    def __call__(self, audio):
        ps = {k: s(audio)[0] for k, s in self.s.items()}
        self.calls.append(ps)
        p, ms = ps[self.drive], 0.0
        return p, ms

sess = Path(sys.argv[1]); drive = sys.argv[2]
summ = json.loads((sess / "summary.json").read_text())
live = [json.loads(l) for l in open(sess / "events.jsonl", encoding="utf-8")]
bot, start = [], None
for e in live:
    if e["type"] == "bot_start": start = e["t"]
    if e["type"] == "bot_stop" and start is not None: bot.append((start, e["t"])); start = None
audio = decode((sess / "session.wav").read_bytes())
m = Multi(drive)
stages = [tuple(map(float, s.split(":"))) for s in summ["stages_command_line"]]
det = TurnDetector(m, endpoint="staged", stages=stages, staged_fallback_s=summ["staged_fallback_s"],
                   comfort_noise=summ.get("comfort_noise", 0.0))
events = []
for i in range(0, audio.size, CHUNK):
    t = i / SAMPLE_RATE
    det.bot_speaking = any(a <= t < b for a, b in bot)
    events += det.push(audio[i:i + CHUNK])
events += det.flush()
ev = [dict(type=e.type, t=e.t, p=e.p, reason=e.reason, speech_s=e.speech_s, bot_speaking=e.bot_speaking,
           compute=e.compute_ms is not None) for e in events]
k = 0
for e in ev:
    if e["compute"]:
        e["ps"] = m.calls[k]; k += 1
print(f"calls {len(m.calls)}, events with p {k}")
lp = [e["p"] for e in live if e["type"] in ("hold", "end_of_turn", "barge_in", "backchannel") and e.get("p") is not None]
rp = [e["p"] for e in ev if e["compute"]]
n = min(len(lp), len(rp))
print(f"live vs replay p ({len(lp)} vs {len(rp)}): max |diff| first {n} = {np.max(np.abs(np.array(lp[:n]) - np.array(rp[:n]))):.4f}")
json.dump(ev, open(sess / "tri-replay.json", "w"), indent=0)
