package eot.core

/** Fixed signal geometry - must equal src/eot/config.py. */
object Audio {
    const val SAMPLE_RATE = 16_000
    const val WINDOW_SAMPLES = 128_000 // 8 s
    const val VAD_FRAME = 512          // Silero VAD frame at 16 kHz (32 ms)
}

/** (seconds after speech end, threshold) of one model check. */
data class Stage(val delayS: Double, val threshold: Double)

/**
 * TurnDetector settings. Defaults equal the Python TurnDetector defaults
 * (src/eot/runtime.py), so a config built from scratch behaves like Python.
 * The app uses endpoint STAGED with one stage (0.2 s) + 1.0 s fallback.
 */
data class DetectorConfig(
    val delayS: Double = 0.2,             // DECISION_DELAY_S (endpoint MODEL)
    val fallbackS: Double = 1.5,          // FALLBACK_S (endpoint MODEL)
    val bargeInMinS: Double = 0.85,       // BARGE_IN_MIN_S
    val minTurnS: Double = 0.2,           // MIN_TURN_S
    val minSpeechFrames: Int = 2,
    val bufferS: Double = 10.0,
    val silenceS: Double = 0.7,           // SILENCE_S (endpoint SILENCE)
    val classicBargeInS: Double = 0.3,    // CLASSIC_BARGE_IN_S
    val stages: List<Stage> = listOf(Stage(0.2, 0.6), Stage(0.5, 0.3)),
    val stagedFallbackS: Double = 1.0,
    val fullWindow: Boolean = false,
    val comfortNoise: Double = 0.0,
    /** Seconds after each speech end at which a Probe (windows for shadow scoring) is captured; null = off. */
    val probeDelayS: Double? = null,
)

enum class Endpoint(val id: String) {
    MODEL("model"), STAGED("staged"), SILENCE("silence");

    companion object {
        fun of(id: String) = entries.first { it.id == id }
    }
}
