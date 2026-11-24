package eot.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

data class VadResult(val active: Boolean, val prob: Float)

interface Vad {
    fun process(frame: FloatArray): VadResult
    fun reset()
}

/**
 * Silero VAD (silero_vad.onnx, silero-vad 6.2.3) with the same hysteresis as
 * eot.runtime.SileroVad. Reference implementation: OnnxVad in scripts/vad_parity.py
 * (same events as the PC runtime's JIT VAD on recorded sessions).
 *
 * Each 512-sample frame is fed with the previous 64 samples in front (zeros at
 * the start); the recurrent state [2, 1, 128] is carried from call to call.
 */
class SileroVad(
    private val env: OrtEnvironment,
    modelPath: String,
    private val on: Double = 0.5,
    private val off: Double = 0.35,
) : Vad, AutoCloseable {
    private val session: OrtSession = env.createSession(modelPath, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(1)
        setInterOpNumThreads(1)
    })
    private val sr = OnnxTensor.createTensor(env, Audio.SAMPLE_RATE.toLong())
    private val x = FloatArray(CONTEXT + Audio.VAD_FRAME)
    private val state = FloatArray(2 * 128)
    var active = false
        private set

    override fun reset() {
        x.fill(0f)
        state.fill(0f)
        active = false
    }

    override fun process(frame: FloatArray): VadResult {
        require(frame.size == Audio.VAD_FRAME) { "VAD frame must be ${Audio.VAD_FRAME} samples" }
        // x = [context (last 64 samples of the previous input) | frame]
        System.arraycopy(x, x.size - CONTEXT, x, 0, CONTEXT)
        System.arraycopy(frame, 0, x, CONTEXT, Audio.VAD_FRAME)
        val prob: Float = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, x.size.toLong())).use { input ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(state), longArrayOf(2, 1, 128)).use { st ->
                session.run(mapOf("input" to input, "state" to st, "sr" to sr)).use { r ->
                    (r.get(1) as OnnxTensor).floatBuffer.get(state)
                    (r.get(0) as OnnxTensor).floatBuffer.get(0)
                }
            }
        }
        active = prob.toDouble() >= (if (active) off else on)
        return VadResult(active, prob)
    }

    override fun close() {
        sr.close()
        session.close()
    }

    companion object {
        const val CONTEXT = 64
    }
}
