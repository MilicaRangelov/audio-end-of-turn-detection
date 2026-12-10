# AudioTurnDetection

End-of-turn detection for voice assistants from audio alone: no speech recognition, no language model.
0.2 s after the user stops speaking, the model estimates the probability that the turn is finished.
The model is the encoder of a pre-trained Whisper (Tiny, Base or Small) with a linear head, and it runs on an
Android phone (ONNX Runtime, int8).

Master thesis code, Faculty of Electronic Engineering, University of Niš.

## Results (short)

| | Tiny | Base | Small | Smart Turn v3.2 |
|---|---|---|---|---|
| Krisp (real English conversation), AUC | 0.783 | 0.844 | 0.861 | 0.873 |
| Krisp, false ends at ≤ 5 % missed ends | 60 % | 49 % | 42 % | 44 % |
| Serbian (JuzneVesti-SR), AUC | 0.739 | 0.804 | 0.822 | 0.773 |
| Phone, int8, ms per decision | 42 | 88–106 | ~260–400 | 39 |

In a conversation simulation at a mean delay of 0.57 s, the models interrupt in 37–41 of 100 pauses, against 53
for a fixed 0.5 s silence threshold.

## Layout

```
src/eot/     library: windows and labels, mel cache, model, losses, augmentation, metrics and
             bootstrap statistics, streaming runtime (VAD -> 0.2 s check -> decision), dataset readers
scripts/     data download, cache building, training, evaluation, ONNX export, calibration,
             latency benchmark, live demos (live_mic, turn_bot, voice_bot)
android/     Android app (Kotlin): live voice bot and on-device benchmark, see android/README.md
```

Data (`data/`), trained models and results (`runs/`) and `*.onnx` files are not in git.
The trained models (Tiny, Base, Small; PyTorch checkpoints, ONNX fp32/int8, calibration) are available on request.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
```

## Pipeline

```powershell
# data and reference models (Hugging Face; gated sets need HF_TOKEN)
python scripts/download_data.py --list
python scripts/download_ami.py
python scripts/download_juznevesti.py

# mel caches (one per training / test set)
python scripts/build_cache.py --name val --split validation --per-class 0
python scripts/build_cache_ami.py --split eval --name ami-eval
python scripts/build_cache_juznevesti.py --name juznevesti

# final recipe: read speech + Easy Turn + AMI, tail swap, noise gate, partial-AUC loss
python scripts/train.py --gate C --train data/cache/train-m data/cache/et-train2 data/cache/ami-train `
    --mix 0.40 0.30 0.30 --val data/cache/val data/cache/et-val2 data/cache/ami-dev `
    --select fp_at_5_fn --select-groups ami-dev et-val2 --epochs 3 --seed 0 `
    --gate-p 0.5 --tail-swap-p 0.8 --loss pauc --whisper data/raw/whisper-base --out runs/base-seed0

# evaluation with confidence intervals (cluster bootstrap, DeLong)
python scripts/score_all.py --models base-s0 smart-turn --sets krisp-0.2 et-clean ami-eval juznevesti
python scripts/compare_scores.py --set krisp-0.2 --models base-s0 smart-turn

# deployment: ONNX fp32/int8, calibration, latency, live demo
python scripts/export_onnx.py --checkpoint runs/base-seed0/best.pt
python scripts/calibrate.py --model runs/base-seed0/onnx/eot-int8.onnx
python scripts/bench_latency.py
python scripts/turn_bot.py --model runs/base-seed0/onnx/eot-int8.onnx --stages 0.2:0.8 --staged-fallback 1.0
```

Model names such as `base-s0` are defined in `src/eot/registry.py`.

## Data and licences

| Set | Use | Licence |
|---|---|---|
| Semantic-VAD EOT (Scicom), 13 languages | training, test | CC BY 4.0 |
| Easy Turn (Mandarin) | training, test | see source |
| AMI Meeting Corpus | training, test | CC BY 4.0 |
| Krisp turn-taking test | test only | see source |
| Smart Turn v3.2 test | test only | see source |
| JuzneVesti-SR (Serbian interviews) | test only | CC BY-SA 4.0 |

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences (table above).
