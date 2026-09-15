"""Fixed signal parameters.

These are not free choices. The published smart-turn-v3 ONNX declares an input
of [batch, 80, 800], and Whisper's front-end uses a 400-sample FFT with a
160-sample hop at 16 kHz, so 800 frames is exactly 8 seconds. Our own model
must use the same geometry for its numbers to be comparable.
"""

SAMPLE_RATE = 16_000
N_FFT = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_MELS = 80

WINDOW_SECONDS = 8.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)  # 128_000
WINDOW_FRAMES = WINDOW_SAMPLES // HOP_LENGTH  # 800

# How long after speech stops the window ends. The runtime cannot wait longer
# than this before deciding, so training windows must be cut the same way.
DECISION_DELAY_S = 0.2
