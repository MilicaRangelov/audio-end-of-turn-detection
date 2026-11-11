#!/usr/bin/env python
"""Test caches with room acoustics: the same windows as a clean test set, in other rooms.

For every condition a cache data/cache/rob-<source>-<condition>/ is written with
the same windows in the same order for all conditions of a source. Every model
is then scored on all of them (scripts/score_all.py --sets rob-...), and because
the windows are the same, the drop from clean is a paired comparison
(scripts/robustness_report.py).

Sources
    krisp     Krisp test, cut 0.2 s after speech end (as eval_krisp.py), 30 speakers
    et-clean  Easy-Turn speaker-disjoint held-out (the clips of data/cache/et-test2), 0.2 s tail
    ami-eval  AMI eval meetings (the windows of data/cache/ami-eval), 12 persons

Conditions (fixed before the first run)
    clean           no change (rebuilt by this script, so the reference uses the same code)
    rev-low         measured RIR with T60 < 0.4 s       (OpenSLR 28 real_rirs_isotropic_noises)
    rev-mid         measured RIR with 0.4 <= T60 < 0.8 s
    rev-high        measured RIR with T60 >= 0.8 s
    snr20/10/5      recorded isotropic room noise at 20 / 10 / 5 dB speech-to-noise
                    (same noise file and offset per window at all three levels)
    rev-mid+snr10   rev-mid, then noise at 10 dB (same RIR and noise as above per window)
    headset, far    ami-eval only: the speaker's headset vs. the table microphone
                    (array 1, channel 1) - a real room, no simulation

Acoustics are applied to the clip before the window is cut (eot.acoustics), so
reverberation and noise fill the 0.2 s after speech end. The padding in front
of short clips stays zero, as in every other cache. Per window the RIR, noise
file and noise offset are drawn from a generator seeded by (seed, kind, row),
so a rebuild gives the same audio.

The index column `utterance` holds the bootstrap cluster - the speaker (Krisp
speaker id, Easy-Turn speaker, AMI global speaker name) - so eval_cache.py
--save-scores clusters by speaker. conditions.parquet has per-window RIR, T60, SNR.

Usage:
    python scripts/build_cache_acoustic.py --bank                 # list the measured RIRs by T60, no cache
    python scripts/build_cache_acoustic.py --source krisp
    python scripts/build_cache_acoustic.py --source et-clean
    python scripts/build_cache_acoustic.py --source ami-eval
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eot import acoustics, ami  # noqa: E402
from eot.audio import decode, fit_window, resample  # noqa: E402
from eot.cache import INDEX_SCHEMA, create_mel, open_cache  # noqa: E402
from eot.config import DECISION_DELAY_S, HOP_LENGTH, SAMPLE_RATE  # noqa: E402
from eot.features import log_mel  # noqa: E402

CACHE = REPO_ROOT / "data" / "cache"
CONDITIONS = {
    "krisp": ["clean", "rev-low", "rev-mid", "rev-high", "snr20", "snr10", "snr5", "rev-mid+snr10"],
    "et-clean": ["clean", "rev-low", "rev-mid", "rev-high", "snr20", "snr10", "snr5", "rev-mid+snr10"],
    "ami-eval": ["headset", "far"],
}
T60_BINS = {"rev-low": (0.0, 0.4), "rev-mid": (0.4, 0.8), "rev-high": (0.8, 99.0)}
CONDITIONS_SCHEMA = pa.schema([("row", pa.int64()), ("rir", pa.string()), ("t60", pa.float32()),
                               ("snr_db", pa.float32()), ("noise", pa.string())])


def cache_name(source: str, cond: str) -> str:
    return f"rob-{source}-{cond.replace('+', '_')}"


def rng_for(seed: int, kind: str, row: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(kind.encode()), row])


# --------------------------------------------------------------------------- sources
# Each yields dicts: audio (float32, the clip up to and including the cut), cut (samples),
# label, kind, cluster, language, source_file, source_row, end_s, speech_end_s, pause_s.
# ami-eval yields audio per condition instead (audio_headset / audio_far).


def krisp_items():
    from eval_krisp import KRISP, load_rows

    n = pq.ParquetFile(KRISP).metadata.num_rows

    def gen():
        for i, (audio, speech_end, shift, meta) in enumerate(load_rows(KRISP)):
            cut = int(round((speech_end + DECISION_DELAY_S) * SAMPLE_RATE))
            yield dict(audio=audio[:cut], label=int(shift), kind="shift" if shift else "hold",
                       cluster=str(meta["speaker"]), language="en", source_file="krisp-ood/test.parquet",
                       source_row=i, end_s=speech_end + DECISION_DELAY_S, speech_end_s=speech_end,
                       pause_s=meta["silence"])
    return n, gen()


def et_items(seed: int):
    from build_cache_easyturn import TRAIN_CLASSES, append_tail, list_train, read_train

    base = open_cache(CACHE / "et-test2")
    uids = set(base.column("utterance").tolist())
    label_of = dict(zip(base.column("utterance").tolist(), base.column("label").tolist()))
    kind_of = dict(zip(base.column("utterance").tolist(), base.column("kind").tolist()))
    keys = []
    for cls in TRAIN_CLASSES:
        keys += [(k, t) for k, t in list_train(cls) if k in uids]
    if len(keys) != len(uids):
        sys.exit(f"found {len(keys)} of {len(uids)} et-test2 clips in data/shards")

    def gen():
        for i, (uid, speaker, wav, shard) in enumerate(read_train(keys)):
            audio = decode(wav)
            speech_end = audio.shape[0] / SAMPLE_RATE
            audio = append_tail(audio, DECISION_DELAY_S, rng_for(seed, "tail", i))
            yield dict(audio=audio, label=int(label_of[uid]), kind=kind_of[uid], cluster=speaker, language="zh",
                       source_file=f"easy-turn/{shard}/{uid}", source_row=i,
                       end_s=speech_end + DECISION_DELAY_S, speech_end_s=speech_end, pause_s=float("nan"))
    return len(keys), gen()


def read_wav(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return resample(audio, sr, SAMPLE_RATE) if sr != SAMPLE_RATE else audio


def frame_energy(audio: np.ndarray) -> np.ndarray:
    k = audio.shape[0] // HOP_LENGTH
    return np.log10((audio[: k * HOP_LENGTH].reshape(k, HOP_LENGTH).astype(np.float64) ** 2).mean(axis=1) + 1e-10)


def array_lag_s(headsets: list[np.ndarray], far: np.ndarray, seconds: float = 600.0, max_lag_s: float = 1.0) -> float:
    """Lag of the table microphone behind the headsets (s), from 10 ms log-energy cross-correlation."""
    n = int(seconds * 100)
    h = np.max(np.stack([frame_energy(a)[:n] for a in headsets if a.shape[0] >= n * HOP_LENGTH]), axis=0)
    f = frame_energy(far)[: h.size]
    h, f = (h - h.mean()) / h.std(), (f - f.mean()) / f.std()
    lags = np.arange(-int(max_lag_s * 100), int(max_lag_s * 100) + 1)
    corr = [np.dot(h[max(0, -l): h.size - max(0, l)], f[max(0, l): f.size - max(0, -l)]) for l in lags]
    return float(lags[int(np.argmax(corr))] / 100)


def ami_items():
    base = open_cache(CACHE / "ami-eval")
    persons = {(s.meeting, s.agent): s.global_name for s in ami.speakers()}
    channels = {(s.meeting, s.agent): s.channel for s in ami.speakers()}
    utt, src_row = base.column("utterance").tolist(), base.column("source_row").tolist()
    meetings = sorted({u.split(".")[0] for u in utt})
    starts = {}
    for m in meetings:
        agents = sorted({u.split(".")[1] for u in utt if u.startswith(m + ".")})
        all_agents = [s.agent for s in ami.speakers() if s.meeting == m]
        ws, _ = ami.derive(m, all_agents)
        starts.update({(w.meeting, w.agent, w.word_index): w.turn_start_s for w in ws})
        missing = [a for a in agents if (m, a) not in channels]
        if missing:
            sys.exit(f"{m}: no channel for {missing}")
    for m in meetings:
        if not (ami.AUDIO / m / f"{m}.Array1-01.wav").exists():
            sys.exit(f"{m}.Array1-01.wav missing - run scripts/download_acoustics.py --only ami")
    order = sorted(range(len(utt)), key=lambda i: utt[i])
    labels, kinds = base.column("label").tolist(), base.column("kind").tolist()
    end_s, se_s, pause_s = base.column("end_s").tolist(), base.column("speech_end_s").tolist(), base.column("pause_s").tolist()

    def gen():
        cur_m, cur_key, far, head, lag = None, None, None, None, 0.0
        for i in order:
            m, a = utt[i].split(".")
            if m != cur_m:
                heads = [read_wav(ami.AUDIO / m / f"{m}.Headset-{channels[(m, x)]}.wav")
                         for x in sorted({u.split('.')[1] for u in utt if u.startswith(m + '.')})]
                far = read_wav(ami.AUDIO / m / f"{m}.Array1-01.wav")
                lag = array_lag_s(heads, far)
                print(f"  {m}: table microphone lag {lag * 1000:+.0f} ms vs headsets"
                      + ("  (corrected)" if abs(lag) > 0.02 else ""), flush=True)
                if abs(lag) <= 0.02:
                    lag = 0.0
                del heads
                cur_m, cur_key = m, None
            if (m, a) != cur_key:
                head = read_wav(ami.AUDIO / m / f"{m}.Headset-{channels[(m, a)]}.wav")
                cur_key = (m, a)
            key = (m, a, src_row[i])
            if key not in starts:
                sys.exit(f"window {key} not re-derived - annotations changed?")
            s0, s1 = starts[key], end_s[i]
            seg = lambda x, off: x[max(0, int(round((s0 + off) * SAMPLE_RATE))): int(round((s1 + off) * SAMPLE_RATE))]  # noqa: E731
            yield dict(audio_headset=seg(head, 0.0), audio_far=seg(far, lag), label=int(labels[i]), kind=kinds[i],
                       cluster=persons[(m, a)], language="en", source_file=f"ami/{m}.{a}", source_row=i,
                       end_s=s1, speech_end_s=se_s[i], pause_s=pause_s[i])
    return len(utt), gen()


# --------------------------------------------------------------------------- conditions


class Banks:
    def __init__(self):
        t0 = time.time()
        self.rirs = acoustics.real_rir_bank()
        self.rir_audio = {r.path.stem: acoustics.prepare_rir(acoustics.read_mono(r.path)) for r in self.rirs}
        self.by_bin = {b: [r for r in self.rirs if lo <= r.t60 < hi] for b, (lo, hi) in T60_BINS.items()}
        _, noise_files = acoustics.real_files()
        self.noises = [(p.stem, acoustics.read_mono(p)) for p in noise_files]
        self.noises = [(n, a) for n, a in self.noises if a.shape[0] >= 2 * SAMPLE_RATE and np.abs(a).max() > 0]
        print(f"banks: {len(self.rirs)} measured RIRs, {len(self.noises)} recorded noises ({time.time() - t0:.0f}s)")
        for b, rs in self.by_bin.items():
            src = collections.Counter(r.source for r in rs)
            t = [r.t60 for r in rs]
            print(f"  {b:<9} {len(rs):>4} RIRs  T60 median {np.median(t) if t else float('nan'):.2f} s  {dict(src)}")
        nan = sum(1 for r in self.rirs if not np.isfinite(r.t60))
        if nan:
            print(f"  {nan} RIRs with no T60 estimate (left out)")
        for b, rs in self.by_bin.items():
            if len(rs) < 5:
                sys.exit(f"bin {b} has only {len(rs)} RIRs - adjust T60_BINS before running")
        if not self.noises:
            sys.exit("no recorded noise files")


def apply(cond: str, audio: np.ndarray, row: int, banks: Banks | None, seed: int) -> tuple[np.ndarray, dict]:
    info = {"rir": "", "t60": float("nan"), "snr_db": float("nan"), "noise": ""}
    out = audio
    for part in cond.split("+"):
        if part == "clean":
            continue
        if part.startswith("rev-"):
            rng = rng_for(seed, part, row)
            r = banks.by_bin[part][int(rng.integers(len(banks.by_bin[part])))]
            out = acoustics.reverberate(out, banks.rir_audio[r.path.stem])
            info.update(rir=r.path.stem, t60=r.t60)
        elif part.startswith("snr"):
            rng = rng_for(seed, "noise", row)  # same file and offset at every SNR
            name, noise = banks.noises[int(rng.integers(len(banks.noises)))]
            snr = float(part[3:])
            out = acoustics.add_noise(out, noise, snr, rng)
            info.update(snr_db=snr, noise=name)
        else:
            raise ValueError(part)
    return out, info


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=list(CONDITIONS))
    ap.add_argument("--conditions", nargs="+", default=None, help="default: all for the source")
    ap.add_argument("--bank", action="store_true", help="only load and list the RIR / noise banks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.bank:
        Banks()
        return 0
    if not args.source:
        sys.exit("give --source (or --bank)")
    conds = args.conditions or CONDITIONS[args.source]
    roots = {c: CACHE / cache_name(args.source, c) for c in conds}
    for c, r in roots.items():
        if (r / "meta.json").exists() and not args.force:
            sys.exit(f"{r} exists - use --force to rebuild")
    banks = Banks() if any(p.startswith(("rev", "snr")) for c in conds for p in c.split("+")) else None

    t0 = time.time()
    n, items = {"krisp": krisp_items, "et-clean": lambda: et_items(args.seed), "ami-eval": ami_items}[args.source]()
    print(f"{args.source}: {n:,} windows x {len(conds)} conditions -> "
          f"{n * len(conds) * 80 * 800 * 2 / 2**30:.1f} GB", flush=True)
    mels = {c: create_mel(roots[c], n) for c in conds}
    infos = {c: [] for c in conds}
    rows: list[dict] = []
    buf = {c: ([], []) for c in conds}

    def flush(c):
        ks, ws = buf[c]
        if ks:
            feats = log_mel(np.stack(ws), device=args.device).to("cpu").numpy().astype(np.float16)
            mels[c][ks[0]: ks[0] + len(ks)] = feats
            ks.clear(); ws.clear()

    for k, it in enumerate(items):
        for c in conds:
            if args.source == "ami-eval":
                audio, info = it[f"audio_{c}"], {"rir": "", "t60": float("nan"), "snr_db": float("nan"), "noise": ""}
            else:
                audio, info = apply(c, it["audio"], k, banks, args.seed)
            buf[c][0].append(k)
            buf[c][1].append(fit_window(audio, align="right"))
            infos[c].append(dict(row=k, **info))
            if len(buf[c][0]) >= args.batch:
                flush(c)
        rows.append(dict(row=k, language=it["language"], label=it["label"], kind=it["kind"], utterance=it["cluster"],
                         source_file=it["source_file"], source_row=it["source_row"], end_s=float(it["end_s"]),
                         speech_end_s=float(it["speech_end_s"]), pause_s=float(it["pause_s"])))
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1:>7,}/{n:,}  ({(k + 1) / (time.time() - t0):.0f} windows/s)", flush=True)
    for c in conds:
        flush(c)
    if len(rows) != n:
        sys.exit(f"expected {n} windows, got {len(rows)}")

    index = pa.Table.from_pylist(rows, schema=INDEX_SCHEMA)
    counts = collections.Counter(r["label"] for r in rows)
    for c in conds:
        mels[c].flush()
        pq.write_table(index, roots[c] / "index.parquet")
        pq.write_table(pa.Table.from_pylist(infos[c], schema=CONDITIONS_SCHEMA), roots[c] / "conditions.parquet")
        meta = {"name": roots[c].name, "source": args.source, "condition": c, "seed": args.seed, "rows": n,
                "shape": list(mels[c].shape), "dtype": "float16", "delay_s": DECISION_DELAY_S,
                "counts": {"end": counts[1], "pause": counts[0]},
                "clusters": len({r["utterance"] for r in rows}),
                "note": "index column `utterance` holds the speaker (bootstrap cluster)",
                "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if banks is not None and c.startswith("rev"):
            meta["t60_bin_s"] = T60_BINS[c.split("+")[0]]
        (roots[c] / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {(time.time() - t0) / 60:.1f} min: {', '.join(r.name for r in roots.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
