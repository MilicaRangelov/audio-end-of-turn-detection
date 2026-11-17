Live A/B analysis (2026-11-18). Run from the repo root, sessions = runs/bot/<id> folders.
1. replay3.py <session> <pauc|combo>   replays session.wav; the session's model drives the decisions (reproduces the
   live run exactly), pauc / combo / smart-turn all score the same windows -> <session>/tri-replay.json
2. language.py <session> ...           Whisper-Small language ID of the 6 s before each check -> decisions-lang.json
3. compare.py <session> ...            AUC per model on identical audio, paired bootstrap, split en / other, thresholds
decisions.py <session> ...             per-session summary of the live decisions (proxy truth: hold+resume = pause,
                                       hold+fallback = end, model end + speech within 0.25 s = cut-in)
