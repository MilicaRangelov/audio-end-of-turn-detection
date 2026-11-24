package eot.core

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** 16-bit PCM mono WAV <-> float32 (x / 32768, as soundfile reads it). */
object Wav {
    fun read(bytes: ByteArray): FloatArray {
        val (pcm, rate) = readAny(bytes)
        require(rate == Audio.SAMPLE_RATE) { "need 16 kHz, got $rate Hz" }
        return pcm
    }

    /** Any-rate 16-bit PCM WAV, channels averaged to mono; returns (samples, sample rate). */
    fun readAny(bytes: ByteArray): Pair<FloatArray, Int> {
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(String(bytes, 0, 4) == "RIFF" && String(bytes, 8, 4) == "WAVE") { "not a WAV file" }
        var pos = 12
        var channels = 0
        var bits = 0
        var rate = 0
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4)
            val size = b.getInt(pos + 4)
            val body = pos + 8
            if (id == "fmt ") {
                channels = b.getShort(body + 2).toInt()
                rate = b.getInt(body + 4)
                bits = b.getShort(body + 14).toInt()
            } else if (id == "data") {
                require(bits == 16 && channels >= 1) { "need 16-bit PCM, got $bits bit, $channels ch" }
                val n = minOf(size, bytes.size - body) / (2 * channels)
                val out = FloatArray(n) { i ->
                    var s = 0f
                    for (c in 0 until channels) s += b.getShort(body + 2 * (i * channels + c)) / 32768f
                    s / channels
                }
                return out to rate
            }
            pos = body + size + (size and 1)
        }
        error("no data chunk")
    }

    fun read(file: File) = read(file.readBytes())

    /** Linear resampling, as eot.audio.resample (only for TTS audio -> the 16 kHz bot track). */
    fun resample(audio: FloatArray, from: Int, to: Int = Audio.SAMPLE_RATE): FloatArray {
        if (from == to || audio.isEmpty()) return audio
        val nOut = Math.round(audio.size.toDouble() / from * to).toInt()
        if (nOut <= 1 || audio.size < 2) return FloatArray(nOut) { audio[0] }
        val step = (audio.size - 1).toDouble() / (nOut - 1)
        return FloatArray(nOut) { i ->
            val x = i * step
            val k = x.toInt().coerceAtMost(audio.size - 2)
            val f = (x - k).toFloat()
            audio[k] * (1 - f) + audio[k + 1] * f
        }
    }

    /** Writes a 16 kHz mono 16-bit WAV (clipped to [-1, 1]). */
    fun write(out: OutputStream, audio: FloatArray, n: Int = audio.size) {
        val data = n * 2
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + data).put("WAVE".toByteArray())
        h.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1)
            .putInt(Audio.SAMPLE_RATE).putInt(Audio.SAMPLE_RATE * 2).putShort(2).putShort(16)
        h.put("data".toByteArray()).putInt(data)
        out.write(h.array())
        val body = ByteBuffer.allocate(data).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until n) body.putShort((audio[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort())
        out.write(body.array())
    }

    fun bytes(audio: FloatArray): ByteArray = ByteArrayOutputStream().also { write(it, audio) }.toByteArray()
}
