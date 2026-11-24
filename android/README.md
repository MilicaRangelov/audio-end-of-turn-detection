# EOT Turn - Android app

End-of-turn detection on the phone: Silero VAD + our model (Whisper-Base or Whisper-Tiny pauc,
int8) + smart-turn as the reference, all through ONNX Runtime on the CPU. Plan and steps:
`Master/Final/PLAN-Android.md`.

```
core/   plain Kotlin: TurnDetector (port of src/eot/runtime.py), SileroVad, OnnxScorer,
        Window (padding), Manifest/GoldenSet. JVM unit tests run on the PC, no phone.
app/    Android UI. Now: benchmark screen (M4). Next: live bot screen (M5), test mode (M6).
testdata/  recorded sessions + expected Python events (git-ignored, your voice)
```

## 1. Generate the model files (PC, repo root)

```powershell
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe scripts\export_mobile.py      # -> android/app/src/main/assets (+ parity table)
.venv\Scripts\python.exe scripts\vad_parity.py         # ONNX VAD == PC VAD (events)
.venv\Scripts\python.exe scripts\replay_reference.py   # -> android/testdata (expected events)
```

Look for `PARITY PASS` and `VAD PARITY PASS`.

## 2. Install (once)

1. Android Studio (stable) from developer.android.com/studio - default options. It brings its
   own JDK and the Android SDK.
2. Phone: Settings -> About phone -> Software information -> tap "Build number" 7 times.
   Then Settings -> Developer options -> USB debugging ON. Connect the USB cable, accept
   "Allow USB debugging".

## 3. Open and test

1. Android Studio -> Open -> select the `android` folder. Let Gradle sync finish (first time
   downloads Gradle and libraries, several minutes). If it offers to upgrade the Android Gradle
   plugin, say "Don't remind me" for now.
2. Unit tests (PC, no phone): Gradle panel (elephant icon, right) -> EotTurn -> core -> Tasks ->
   verification -> `test`. Look in the Run window for:
   - `GoldenTest`: fp32 rows max |dP| below 1e-3, flips 0
   - `ReplayTest`: every line ends with `same`
3. Phone: pick the device in the toolbar, press Run (green triangle). In the app press
   **Run benchmark**, wait (a few minutes, keep the phone plugged in), then **Share report**
   (e-mail / Drive / Quick Share the JSON to the PC).
