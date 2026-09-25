#!/usr/bin/env python
"""Build speaker- and conversation-disjoint train/val/test splits for Easy-Turn.

Why this exists: Easy-Turn's own test set is not speaker-disjoint from its
training shards (at least 35 shared speakers, ~20% of test clips, measured on a
partial scan), and sampling clips at random from the shards puts the same
conversation on both sides of a split. Either way a model trained on Easy-Turn
cannot be honestly evaluated on it.

The unit of partition is the CONVERSATION, not the clip and not the speaker.
`complete_real` and `incomplete_real` are different cuts of the same dialogues,
so a conversation must land wholly in one split or its turns appear in training
and evaluation with opposite labels. Speakers are then checked for leakage and
any speaker straddling two splits is reported - with two-party telephone
dialogue a speaker can appear in several conversations, so a conversation-level
split does not guarantee speaker disjointness, and the residual is worth
knowing rather than assuming away.

`wait` clips carry no conversation id (each is an independent prompt-generated
utterance) so they are partitioned by speaker instead.

Pass 1 reads only tar headers and the small `.speaker` members, so it never
touches audio. The output is a JSON manifest that build_cache_easyturn.py reads
with --split-manifest.

Usage:
    python scripts/split_easyturn.py
    python scripts/split_easyturn.py --val-frac 0.1 --test-frac 0.1 --seed 0
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARDS = REPO_ROOT / "data" / "shards"

# Directory name -> class label used by build_cache_easyturn.py
CLASS_DIRS = {
    "complete_real": "complete",
    "incomplete_real": "incomplete",
    "backchannel_real": "backchannel",
    "wait": "wait",
}

# magicdata keys look like  <conversation>_<index>_<start>_<end>
KEY_RE = re.compile(r"^(?P<conv>.+?)_\d+_[\d-]+_[\d-]+$")


def conversation_of(key: str) -> str | None:
    m = KEY_RE.match(key)
    return m.group("conv") if m else None


def scan() -> list[dict]:
    """One pass over every shard: key, class, conversation, speaker, shard."""
    clips: list[dict] = []
    for dirname, cls in CLASS_DIRS.items():
        root = SHARDS / dirname
        if not root.is_dir():
            print(f"  {dirname}: not extracted, skipping")
            continue
        tars = sorted(root.rglob("*.tar"))
        before = len(clips)
        for tar in tars:
            speakers: dict[str, str] = {}
            keys: list[str] = []
            with tarfile.open(tar, "r:") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    key, _, ext = m.name.rpartition(".")
                    if ext == "wav":
                        keys.append(key)
                    elif ext == "speaker":
                        speakers[key] = tf.extractfile(m).read().decode().strip()
            for key in keys:
                clips.append({
                    "key": key,
                    "cls": cls,
                    "dir": dirname,
                    "shard": str(tar.relative_to(SHARDS)),
                    "speaker": speakers.get(key, ""),
                    "conversation": conversation_of(key),
                })
        print(f"  {dirname}: {len(tars)} shards, {len(clips) - before:,} clips", flush=True)
    return clips


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def group_key(clip: dict) -> str:
    """The unit that must not be split: a conversation, or a `wait` speaker."""
    if clip["conversation"]:
        return f"conv:{clip['conversation']}"
    return f"spk:{clip['speaker'] or clip['key']}"


def components(clips: list[dict]) -> dict[str, str]:
    """Map group -> component id, merging any groups that share a speaker.

    Partitioning conversations alone does not give speaker disjointness: a
    speaker appearing in two conversations leaks whenever those conversations
    land in different splits. Linking them and assigning whole components
    removes that by construction, at the cost of coarser granularity.
    """
    uf = UnionFind()
    by_speaker: dict[str, set[str]] = collections.defaultdict(set)
    for c in clips:
        g = group_key(c)
        uf.find(g)
        if c["speaker"]:
            by_speaker[c["speaker"]].add(g)
    for groups in by_speaker.values():
        it = iter(groups)
        first = next(it)
        for other in it:
            uf.union(first, other)
    return {g: uf.find(g) for g in list(uf.parent)}


def assign_components(sizes: dict[str, int], val_frac: float, test_frac: float,
                      rng: random.Random) -> dict[str, str]:
    """Greedy largest-first assignment of components to hit target clip shares.

    Components differ in size by orders of magnitude, so a random assignment
    misses the target fractions badly. Placing the largest component first, into
    whichever split is furthest below quota, keeps the split sizes close.
    """
    total = sum(sizes.values())
    targets = {"train": 1.0 - val_frac - test_frac, "val": val_frac, "test": test_frac}
    quota = {k: v * total for k, v in targets.items()}
    filled = {k: 0 for k in targets}
    order = sorted(sizes, key=lambda c: (-sizes[c], c))
    rng.shuffle(order[int(len(order) * 0.2):])  # tie-break the long tail randomly
    out = {}
    for comp in order:
        # deficit relative to quota, so small quotas are not starved
        pick = max(filled, key=lambda k: (quota[k] - filled[k]) / max(quota[k], 1))
        out[comp] = pick
        filled[pick] += sizes[comp]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "easyturn_splits.json"))
    args = parser.parse_args()

    if not SHARDS.is_dir():
        sys.exit(f"no shards at {SHARDS} - run scripts/extract_data.py first")

    t0 = time.time()
    print("pass 1: scanning shard headers (no audio read)")
    clips = scan()
    if not clips:
        sys.exit("no clips found")
    print(f"  {len(clips):,} clips in {time.time() - t0:.0f}s\n")

    rng = random.Random(args.seed)

    comp_of = components(clips)
    comp_sizes: collections.Counter = collections.Counter()
    for c in clips:
        comp_sizes[comp_of[group_key(c)]] += 1
    comp_split = assign_components(dict(comp_sizes), args.val_frac, args.test_frac, rng)
    for c in clips:
        c["split"] = comp_split[comp_of[group_key(c)]]

    n_groups = len({group_key(c) for c in clips})
    biggest = comp_sizes.most_common(1)[0]
    print(f"{n_groups:,} groups (conversations + wait speakers) merged into "
          f"{len(comp_sizes):,} speaker-linked components (seed {args.seed})")
    print(f"  largest component: {biggest[1]:,} clips "
          f"({biggest[1] / len(clips) * 100:.1f}% of the corpus)")

    # ---- report ------------------------------------------------------------
    counts: dict = collections.defaultdict(collections.Counter)
    for c in clips:
        counts[c["cls"]][c["split"]] += 1
    header = f"{'class':<14}{'train':>10}{'val':>9}{'test':>9}{'total':>10}"
    print(f"\n{header}\n" + "-" * len(header))
    for cls in CLASS_DIRS.values():
        if cls not in counts:
            continue
        c = counts[cls]
        print(f"{cls:<14}{c['train']:>10,}{c['val']:>9,}{c['test']:>9,}"
              f"{sum(c.values()):>10,}")
    total = collections.Counter(c["split"] for c in clips)
    print(f"{'ALL':<14}{total['train']:>10,}{total['val']:>9,}{total['test']:>9,}{len(clips):>10,}")

    # Speaker leakage is the number that matters: a conversation-level split does
    # not guarantee it, because a speaker can appear in several conversations.
    by_split = collections.defaultdict(set)
    for c in clips:
        if c["speaker"]:
            by_split[c["split"]].add(c["speaker"])
    print("\nspeaker leakage between splits:")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = by_split[a] & by_split[b]
        affected = sum(1 for c in clips if c["split"] == b and c["speaker"] in shared)
        n_b = sum(1 for c in clips if c["split"] == b)
        print(f"  {a} & {b}: {len(shared)} speakers shared -> {affected:,} of {n_b:,} "
              f"{b} clips ({affected / max(n_b, 1) * 100:.1f}%)")

    print()
    print("conversation leakage: 0 by construction - each conversation is assigned "
          "once, globally, so it cannot span two splits.")

    # ---- write manifest ----------------------------------------------------
    manifest = {
        "source": "ASLP-lab/Easy-Turn-Trainset (real subset), data/shards",
        "components": len(comp_sizes),
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "unit": "connected component of the speaker-conversation graph "
                "(conversations, or speakers for `wait`, linked by shared speakers)",
        "counts": {cls: dict(c) for cls, c in counts.items()},
        "speaker_leakage": {
            f"{a}&{b}": len(by_split[a] & by_split[b])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        },
        "splits": {c["key"]: c["split"] for c in clips},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    size_mb = out.stat().st_size / 2**20
    print(f"\nmanifest: {out}  ({size_mb:.1f} MB, {len(clips):,} keys)")
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    print("\nNext:")
    print("  python scripts/build_cache_easyturn.py --name et-train2 --use-split train --per-class 20000")
    print("  python scripts/build_cache_easyturn.py --name et-val2   --use-split val")
    print("  python scripts/build_cache_easyturn.py --name et-test2  --use-split test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
