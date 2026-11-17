#!/usr/bin/env python
"""Download datasets and reference models for end-of-turn detection (EOT).

Primeri:
    python scripts/download_data.py --list
    python scripts/download_data.py easy-turn-test --dry-run
    python scripts/download_data.py easy-turn-test
    python scripts/download_data.py easy-turn-train --include "*000[0-4].tar"
    python scripts/download_data.py smart-turn-v3 krisp-ood

For gated datasets, request access on Hugging Face first, then set the token
in the environment:  setx HF_TOKEN hf_xxx   (or:  hf auth login)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

try:
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )
    from huggingface_hub.utils import disable_progress_bars, enable_progress_bars
except ImportError:  # pragma: no cover
    sys.exit(
        " Huggingface_hub is missing.\n"
        "  .venv\\Scripts\\pip install -r requirements.txt"
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "data" / "raw"


@dataclass(frozen=True)
class Source:
    repo_id: str
    repo_type: str  
    role: str  
    license: str
    approx: str 
    note: str
    gated: bool = False
    default_include: tuple[str, ...] = field(default_factory=tuple)
    default_exclude: tuple[str, ...] = field(default_factory=tuple)


SCICOM_REPO = "Scicom-intl/semantic-vad-eot"


def _scicom(lang: str, approx: str, note: str) -> Source:
    """One language config of Scicom-intl/semantic-vad-eot.

    The pattern matches that language in every split (root train, train/,
    validation/, test/), so each language arrives with its own eval data.
    """
    return Source(
        repo_id=SCICOM_REPO,
        repo_type="dataset",
        role="train",
        license="CC BY 4.0",
        approx=approx,
        note=note
        + " No binary label column: labels are derived from silence_spans - the"
        " span ending at `duration` is the end of turn, interior spans are"
        " intra-turn pauses.",
        default_include=(f"*ml-{lang}-*.parquet", "README.md"),
    )


SOURCES: dict[str, Source] = {
    "easy-turn-train": Source(
        repo_id="ASLP-lab/Easy-Turn-Trainset",
        repo_type="dataset",
        role="train",
        license="Apache-2.0",
        approx="90.7 GB (10.6 GB real + 79.5 GB synthetic)",
        note="Base of the training set, en+zh. Contains real and synthetic data. Synthetic part is used only if Gate B passes.",
        default_include=(
            "trainset/*_real.tar.gz",
            "trainset/wait.tar.gz",
            "README.md",
        ),
    ),
    "easy-turn-test": Source(
        repo_id="ASLP-lab/Easy-Turn-Testset",
        repo_type="dataset",
        role="test",
        license="Apache-2.0",
        approx="small (< 1 GB)",
        note="Main held-out set. Download first and freeze before any training.",
    ),
    "smart-turn-train": Source(
        repo_id="pipecat-ai/smart-turn-data-v3.2-train",
        repo_type="dataset",
        role="dev",
        license="not declared",
        approx="few GB (parquet)",
        note="ONLY for early pipeline development. The data license is not declared - "
        "it is not included in the final model or the results in the paper.",
    ),
    "krisp-ood": Source(
        repo_id="Krisp-AI/turn-taking-test-v1",
        repo_type="dataset",
        role="ood",
        license="CC BY-NC 4.0 (non-commercial)",
        approx="small (< 1 GB)",
        note="Out-of-distribution test. Download only if you want to evaluate the model on a different domain. ",
        gated=True,
    ),
    "emilia": Source(
        repo_id="amphion/Emilia-Dataset",
        repo_type="dataset",
        role="dev",
        license="CC BY-NC 4.0 (non-commercial)",
        approx="~ 1.5 GB",
        note="Large dataset of real conversations in English. Download only a small subset for development. The full dataset is not needed for training or evaluation.",
        gated=True,
        default_include=("Emilia/EN/*0000*.tar", "*.json", "*.md"),
    ),
    # --- Scicom-intl/semantic-vad-eot (CC BY 4.0, 13 languages) -----------------
    # Chosen training mix: English (Germanic), Polish + Russian (Slavic, closest
    # to Serbian), Spanish (Romance), Mandarin (cross-corpus control vs Easy-Turn).
    "scicom-en": _scicom("english", "7.8 GB", "Germanic. Main training language."),
    "scicom-pl": _scicom("polish", "6.5 GB", "Slavic - closest family to Serbian."),
    "scicom-ru": _scicom("russian", "4.4 GB", "Slavic - second related language."),
    "scicom-es": _scicom("spanish", "9.7 GB", "Romance - third language family."),
    "scicom-zh": _scicom("mandarin", "2.4 GB", "Same language as Easy-Turn, so it gives a same-language cross-corpus control."),
    "scicom-de": _scicom("german", "8.9 GB", "Optional extra Germanic language."),
    "scicom-fr": _scicom("french", "10.9 GB", "Optional extra Romance language."),
    "scicom-it": _scicom("italian", "26.5 GB", "Largest language in the corpus."),
    "scicom-eval": Source(
        repo_id=SCICOM_REPO,
        repo_type="dataset",
        role="test",
        license="CC BY 4.0",
        approx="2.5 GB",
        note="validation + test splits for ALL 13 languages. Needed to measure "
        "transfer to languages that were never trained on.",
        default_include=("data/validation/*.parquet", "data/test/*.parquet", "README.md"),
    ),
    "smart-turn-test": Source(
        repo_id="pipecat-ai/smart-turn-data-v3.2-test",
        repo_type="dataset",
        role="test",
        license="not declared",
        approx="4.5 GB (31,527 samples, 23 languages)",
        note="Exactly the set behind the published numbers in "
        "smart-turn-v3/benchmarks/. Used ONLY to validate the evaluation "
        "harness against a known result, never for training.",
    ),
    "smart-turn-v3": Source(
        repo_id="pipecat-ai/smart-turn-v3",
        repo_type="model",
        role="model",
        license="BSD-2-Clause",
        approx="< 50 MB",
        note="Reference model for turn-taking prediction. Download only if you want to use it as a baseline or for feature extraction.",
    ),
    "whisper-tiny": Source(
        repo_id="openai/whisper-tiny",
        repo_type="model",
        role="model",
        license="Apache-2.0",
        approx="~150 MB",
        note="Backbone model for speech recognition.",
        default_exclude=("*.msgpack", "*.h5", "*tf_model*", "*flax*"),
    ),
    "whisper-base": Source(
        repo_id="openai/whisper-base",
        repo_type="model",
        role="model",
        license="Apache-2.0",
        approx="~300 MB",
        note="Larger backbone (T4/P6): 6 encoder layers x 512.",
        default_exclude=("*.msgpack", "*.h5", "*tf_model*", "*flax*", "pytorch_model.bin"),
    ),
    "whisper-small": Source(
        repo_id="openai/whisper-small",
        repo_type="model",
        role="model",
        license="Apache-2.0",
        approx="~1 GB",
        note="Largest backbone tested (T4/P6): 12 encoder layers x 768.",
        default_exclude=("*.msgpack", "*.h5", "*tf_model*", "*flax*", "pytorch_model.bin"),
    ),
}

# Order that makes sense to download in: small and decisive first.
ALL_ORDER = [
    "easy-turn-test",
    "smart-turn-v3",
    "whisper-tiny",
    "easy-turn-train",
    "krisp-ood",
    "scicom-eval",
    "smart-turn-test",
    "scicom-zh",
    "scicom-ru",
    "scicom-pl",
    "scicom-en",
    "scicom-es",
]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


def cmd_list() -> int:
    print(f"{'key':<18} {'role':<6} {'type':<8} {'gated':<6} repo_id")
    print("-" * 92)
    for key, s in SOURCES.items():
        print(
            f"{key:<18} {s.role:<6} {s.repo_type:<8} "
            f"{'YES' if s.gated else '-':<6} {s.repo_id}"
        )
    print()
    for key, s in SOURCES.items():
        print(f"[{key}]")
        print(f"    size     : {s.approx}")
        print(f"    license  : {s.license}")
        print(f"    note     : {s.note}")
        print(f"    card     : {card_url(s)}")
        print()
    return 0


def check_token(api: HfApi) -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        who = api.whoami(token=token)
        print(f"Hugging Face account: {who.get('name', '?')}")
        return token
    except Exception:
        print(
            "Hugging Face token not found - public datasets still work, "
            "but gated ones do not.\n"
            "  Required:  hf auth login   or   setx HF_TOKEN hf_xxx"
        )
        return None


def card_url(source: Source) -> str:
    prefix = "datasets/" if source.repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{source.repo_id}"


def gated_hint(source: Source) -> None:
    print(
        f"  SKIPPED - gated repository.\n"
        f"    1) open {card_url(source)}\n"
        f"    2) accept the terms / request access and wait for approval\n"
        f"    3) log in:  hf auth login   (or  setx HF_TOKEN hf_xxx)"
    )


def is_gated_error(exc: Exception) -> bool:
    return isinstance(exc, GatedRepoError) or "gated repo" in str(exc).lower()


def free_space(path: Path) -> int:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free


def write_manifest(dest: Path, source: Source, sha: str | None, patterns: dict) -> None:
    total = 0
    files = 0
    for f in dest.rglob("*"):
        if not f.is_file() or f.name == "_manifest.json":
            continue
        if ".cache" in f.relative_to(dest).parts:
            continue
        total += f.stat().st_size
        files += 1
    manifest = {
        "repo_id": source.repo_id,
        "repo_type": source.repo_type,
        "revision": sha,
        "license": source.license,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
        "bytes": total,
        "bytes_human": human(total),
        **patterns,
    }
    (dest / "_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  manifest : {dest / '_manifest.json'}  ({files} files, {human(total)})")


def fetch(key: str, args: argparse.Namespace, api: HfApi, token: str | None) -> bool:
    source = SOURCES[key]
    dest = Path(args.dest).resolve() / key
    include = list(args.include) if args.include else list(source.default_include)
    exclude = list(args.exclude) if args.exclude else list(source.default_exclude)

    print(f"\n=== {key}  ({source.repo_id}) ===")
    if include:
        print(f"  include  : {include}")
    if exclude:
        print(f"  exclude  : {exclude}")
    print(f"  target   : {dest}")

    sha = None
    try:
        info = (
            api.dataset_info(source.repo_id, token=token)
            if source.repo_type == "dataset"
            else api.model_info(source.repo_id, token=token)
        )
        sha = info.sha
        print(f"  revision : {sha}")
    except GatedRepoError:
        gated_hint(source)
        return False
    except RepositoryNotFoundError:
        print("  ERROR - repository does not exist or the token has no access.")
        return False
    except HfHubHTTPError as exc:
        print(f"  ERROR reading metadata: {exc}")
        return False

    common = dict(
        repo_id=source.repo_id,
        repo_type=source.repo_type,
        revision=args.revision or sha,
        token=token,
        allow_patterns=include or None,
        ignore_patterns=exclude or None,
    )

    try:
        disable_progress_bars()
        try:
            plan = snapshot_download(**common, local_dir=str(dest), dry_run=True)
        finally:
            enable_progress_bars()
    except HfHubHTTPError as exc:
        if is_gated_error(exc):
            gated_hint(source)
        else:
            print(f"  ERROR planning download: {exc}")
        return False

    todo = [f for f in plan if f.will_download]
    todo_bytes = sum(f.file_size or 0 for f in todo)
    all_bytes = sum(f.file_size or 0 for f in plan)
    print(
        f"  plan     : {len(plan)} files / {human(all_bytes)}; "
        f"to download {len(todo)} / {human(todo_bytes)}"
    )

    if args.dry_run:
        for f in todo[:15]:
            print(f"      + {f.filename}  ({human(f.file_size or 0)})")
        if len(todo) > 15:
            print(f"      ... and {len(todo) - 15} more")
        return True

    if not todo:
        print("  already downloaded - nothing new.")
        write_manifest(dest, source, sha, {"include": include, "exclude": exclude})
        return True

    free = free_space(dest)
    if todo_bytes > free * 0.95:
        print(
            f"  ABORTED - not enough disk space: need {human(todo_bytes)}, "
            f"free {human(free)}."
        )
        return False

    if todo_bytes > args.confirm_above_gb * 1024**3 and not args.yes:
        answer = input(
            f"  Download {human(todo_bytes)}? [y/N] "
        ).strip().lower()
        if answer not in ("d", "da", "y", "yes"):
            print("  cancelled.")
            return False

    dest.mkdir(parents=True, exist_ok=True)
    start = time.time()
    try:
        snapshot_download(
            **common,
            local_dir=str(dest),
            max_workers=args.workers,
        )
    except KeyboardInterrupt:
        print("\n  interrupted - rerunning resumes where it left off.")
        return False
    except HfHubHTTPError as exc:
        if is_gated_error(exc):
            gated_hint(source)
        else:
            print(f"  ERROR downloading: {exc}")
        return False

    elapsed = time.time() - start
    print(f"  complete : {human(todo_bytes)} in {elapsed / 60:.1f} min")
    write_manifest(dest, source, sha, {"include": include, "exclude": exclude})
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download datasets for the EOT model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "names",
        nargs="*",
        help=f"source keys ({', '.join(SOURCES)}) or 'all'",
    )
    parser.add_argument("--list", action="store_true", help="list the catalog and exit")
    parser.add_argument("--dest", default=str(DEFAULT_DEST), help=f"target folder (default: {DEFAULT_DEST})")
    parser.add_argument("--include", nargs="+", metavar="GLOB", help="download only files matching the pattern")
    parser.add_argument("--exclude", nargs="+", metavar="GLOB", help="skip files matching the pattern")
    parser.add_argument("--revision", help="specific commit/tag instead of the latest")
    parser.add_argument("--dry-run", action="store_true", help="only print what would be downloaded")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads (default: 8)")
    parser.add_argument("--confirm-above-gb", type=float, default=5.0, help="ask for confirmation above this size")
    parser.add_argument("-y", "--yes", action="store_true", help="skip confirmation prompts")
    args = parser.parse_args()

    if args.list or not args.names:
        return cmd_list()

    names = ALL_ORDER if args.names == ["all"] else args.names
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        print(f"Unknown key: {', '.join(unknown)}\nAvailable: {', '.join(SOURCES)}")
        return 2

    api = HfApi()
    token = check_token(api)

    ok, failed = [], []
    for name in names:
        (ok if fetch(name, args, api, token) else failed).append(name)

    print("\n" + "=" * 60)
    print(f"successful: {', '.join(ok) if ok else '-'}")
    if failed:
        print(f"failed    : {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
