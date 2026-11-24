package eot.core

import kotlin.math.min
import kotlin.math.sqrt

/** Port of eot.audio.fit_window (align="right") and zero_mean_unit_var. */
object Window {
    /**
     * Keep the LAST 8 s of [audio], pad the rest with zeros.
     * padStart = true: speech flush against the end (our models).
     * padStart = false + normalize: smart-turn (WhisperFeatureExtractor conventions);
     * normalisation uses the real samples only, before padding.
     */
    fun fit(audio: FloatArray, padStart: Boolean, normalize: Boolean,
            out: FloatArray = FloatArray(Audio.WINDOW_SAMPLES)): FloatArray {
        val w = Audio.WINDOW_SAMPLES
        val n = min(audio.size, w)
        val src = audio.size - n
        val dst = if (padStart) w - n else 0
        out.fill(0f)
        if (!normalize) {
            System.arraycopy(audio, src, out, dst, n)
            return out
        }
        var sum = 0.0
        for (i in src until audio.size) sum += audio[i]
        val mean = if (n > 0) sum / n else 0.0
        var sq = 0.0
        for (i in src until audio.size) { val d = audio[i] - mean; sq += d * d }
        val std = sqrt((if (n > 0) sq / n else 0.0) + 1e-7)
        for (i in 0 until n) out[dst + i] = ((audio[src + i] - mean) / std).toFloat()
        return out
    }
}
