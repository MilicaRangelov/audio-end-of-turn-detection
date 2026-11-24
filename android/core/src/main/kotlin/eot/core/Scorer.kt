package eot.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.exp

/** One model call: calibrated P(end of turn), the raw output, compute time. */
data class Score(val p: Double, val raw: Double, val ms: Double)

interface Scorer {
    /** Threshold for barge-in decisions (Python: EotScorer.threshold). */
    var threshold: Double
    /** Audio kept before the VAD's turn start. */
    val preRollS: Double
    fun score(audio: FloatArray): Score
}

/**
 * A merged model file (audio -> log-mel -> model) from scripts/export_mobile.py.
 * Port of eot.runtime.EotScorer.__call__: pad/normalise, run, Platt for our logit.
 */
class OnnxScorer(
    private val env: OrtEnvironment,
    modelPath: String,
    val model: ModelEntry,
    val variant: String,
    threads: Int = 1,
) : Scorer, AutoCloseable {
    private val v = model.variants.getValue(variant)
    private val session: OrtSession = env.createSession(modelPath, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setInterOpNumThreads(1)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    })
    private val buf = FloatArray(Audio.WINDOW_SAMPLES)
    private val shape = longArrayOf(1, Audio.WINDOW_SAMPLES.toLong())

    override var threshold: Double = v.calibration?.threshold5fn ?: model.threshold
    override val preRollS: Double = model.preRollS

    override fun score(audio: FloatArray): Score {
        val t0 = System.nanoTime()
        Window.fit(audio, model.padStart, model.normalize, buf)
        val raw = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), shape).use { x ->
            session.run(mapOf(model.input to x), setOf(model.output)).use { r ->
                (r.get(0) as OnnxTensor).floatBuffer.get(0).toDouble()
            }
        }
        val p = if (model.outputIsLogit) {
            val c = v.calibration
            val z = if (c != null) c.scale * raw + c.bias else raw
            1.0 / (1.0 + exp(-z))
        } else raw
        return Score(p, raw, (System.nanoTime() - t0) / 1e6)
    }

    override fun close() = session.close()
}
