import json, sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from decisions import auc
rows = []
for d in sys.argv[1:]:
    ev = json.load(open(d + "/tri-replay.json"))
    lang = {round(x["t"], 3): x["lang"] for x in json.load(open(d + "/decisions-lang.json"))}
    for i, e in enumerate(ev):
        if e["type"] not in ("hold", "end_of_turn") or not e["compute"] or e["bot_speaking"]: continue
        rest = ev[i + 1:]
        if e["type"] == "hold":
            nxt = next((r for r in rest if r["type"] in ("resume", "end_of_turn", "speech_start")), None)
            if nxt is None: continue
            truth = nxt["type"] != "end_of_turn"
        else:
            st = next((r for r in rest if r["type"] in ("speech_start", "resume")), None)
            truth = st is not None and st["t"] - e["t"] <= 0.25
        L = lang.get(round(e["t"], 3), "?")
        rows.append(dict(sess=d[-15:], end=not truth, lang="en" if L == "en" else "other", **e["ps"]))
rng = np.random.default_rng(0)
def report(sub, title):
    y = np.array([r["end"] for r in sub])
    print(f"\n{title}: {len(sub)} checks, {y.sum()} real ends, {(~y).sum()} pauses")
    P = {m: np.array([r[m] for r in sub]) for m in ("pauc", "combo", "smart-turn")}
    for m, p in P.items():
        print(f"  {m:<11} AUC {auc(y, p):.3f}   P ends median {np.median(p[y]):.2f}   P pauses median {np.median(p[~y]):.2f}"
              f"   pauses at/above the 50%-of-ends threshold {np.mean(p[~y] >= np.quantile(p[y], 0.5)) * 100:4.0f}%")
    for a, b in (("pauc", "combo"), ("pauc", "smart-turn"), ("combo", "smart-turn")):
        diffs = []
        for _ in range(2000):
            idx = rng.integers(0, len(sub), len(sub)); yy = y[idx]
            if yy.all() or (~yy).all(): continue
            diffs.append(auc(yy, P[a][idx]) - auc(yy, P[b][idx]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"    AUC {a} - {b}: {auc(y, P[a]) - auc(y, P[b]):+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")
report(rows, "BOTH SESSIONS, same audio for all models")
for L in ("en", "other"):
    report([r for r in rows if r["lang"] == L], f"language {L}")
for s in sorted(set(r["sess"] for r in rows)):
    report([r for r in rows if r["sess"] == s], f"session {s}")
print("\n=== same threshold 0.8 vs matched threshold (same audio, both sessions) ===")
for L in ("all", "en", "other"):
    sub = rows if L == "all" else [r for r in rows if r["lang"] == L]
    y = np.array([r["end"] for r in sub]); pc = np.array([r["combo"] for r in sub]); pp = np.array([r["pauc"] for r in sub])
    print(f"{L}: combo@0.80 cut-ins {np.sum(pc[~y] >= 0.8)}/{(~y).sum()}, ends caught {np.sum(pc[y] >= 0.8)}/{y.sum()}  |  "
          f"pauc@0.80 cut-ins {np.sum(pp[~y] >= 0.8)}, caught {np.sum(pp[y] >= 0.8)}")
    for t in (0.85, 0.88, 0.90):
        print(f"      pauc@{t:.2f} cut-ins {np.sum(pp[~y] >= t)}, caught {np.sum(pp[y] >= t)}")
print("\n=== P range and fine thresholds ===")
y = np.array([r["end"] for r in rows])
for m in ("pauc", "combo"):
    p = np.array([r[m] for r in rows]); print(f"{m}: max P {p.max():.3f}, 99th pct {np.percentile(p, 99):.3f}")
for m, ts in (("combo", (0.75, 0.8, 0.85, 0.9)), ("pauc", (0.80, 0.81, 0.82, 0.83, 0.84, 0.85))):
    p = np.array([r[m] for r in rows])
    print(m, "  ".join(f"{t:.2f}: cut {np.sum(p[~y] >= t):>2}/caught {np.sum(p[y] >= t):>2}" for t in ts))
import json as _j
cal = _j.load(open("runs/pauc-seed2/calibration.json")); print({k: {kk: v[kk] for kk in v if kk in ("a","b","scale","bias","method","threshold")} for k, v in cal.items() if isinstance(v, dict)})
cal = _j.load(open("runs/combo-seed2/calibration.json")); print({k: {kk: v[kk] for kk in v if kk in ("a","b","scale","bias","method","threshold")} for k, v in cal.items() if isinstance(v, dict)})
