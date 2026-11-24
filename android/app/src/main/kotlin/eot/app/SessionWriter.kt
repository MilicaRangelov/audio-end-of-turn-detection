package eot.app

import eot.core.Audio
import eot.core.Wav
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * One live session, saved like scripts/turn_bot.py so the PC tools work on it
 * (replay.py, label_session.py):
 *   session.wav    microphone, 16 kHz mono 16-bit (streamed to disk)
 *   bot.wav        what the bot said, on the same timeline
 *   events.jsonl   detector events + bot_start / bot_stop + probe (shadow model P)
 *   summary.json   per rule: turns, response delay, decision counts, marked wrong
 * Thread-safe: the audio thread and the shadow-scoring thread both log.
 */
class SessionWriter(val dir: File, private val config: JSONObject) {
    private val wav = RandomAccessFile(File(dir.apply { mkdirs() }, "session.wav"), "rw")
    private var samples = 0L
    private val events = ArrayList<JSONObject>()
    private val botTrack = ArrayList<Triple<Long, FloatArray, LongArray>>() // start, audio, [stop]
    private val bytes = ByteBuffer.allocate(Audio.VAD_FRAME * 2 * 4).order(ByteOrder.LITTLE_ENDIAN)

    init {
        wav.setLength(0)
        wav.write(ByteArray(44)) // header written on close
    }

    fun audio(chunk: FloatArray, n: Int = chunk.size) {
        val buf = if (n * 2 <= bytes.capacity()) bytes.clear() as ByteBuffer
                  else ByteBuffer.allocate(n * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until n) buf.putShort((chunk[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort())
        wav.write(buf.array(), 0, n * 2)
        samples += n
    }

    @Synchronized fun log(e: JSONObject): JSONObject { events += e; return e }

    @Synchronized fun botStart(sample: Long, audio16k: FloatArray) {
        botTrack += Triple(sample, audio16k, longArrayOf(sample + audio16k.size))
    }

    @Synchronized fun botStop(sample: Long) {
        botTrack.lastOrNull()?.let { it.third[0] = minOf(it.third[0], sample) }
    }

    /** Writes everything; returns the session folder. */
    @Synchronized fun close(): File {
        val data = (samples * 2).toInt()
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + data).put("WAVE".toByteArray())
        h.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1)
            .putInt(Audio.SAMPLE_RATE).putInt(Audio.SAMPLE_RATE * 2).putShort(2).putShort(16)
        h.put("data".toByteArray()).putInt(data)
        wav.seek(0)
        wav.write(h.array())
        wav.close()

        val bot = FloatArray(samples.toInt())
        for ((start, audio, stop) in botTrack) {
            val n = (minOf(stop[0], samples) - start).toInt().coerceIn(0, audio.size)
            for (i in 0 until n) bot[(start + i).toInt()] += audio[i]
        }
        File(dir, "bot.wav").outputStream().use { Wav.write(it, bot) }
        File(dir, "events.jsonl").bufferedWriter().use { w -> events.forEach { w.write(it.toString()); w.newLine() } }
        File(dir, "summary.json").writeText(summary().toString(2))
        return dir
    }

    /** turn_bot.summarize, grouped by rule (silence / staged:<model>). */
    private fun summary(): JSONObject {
        val byRule = JSONObject()
        val counts = HashMap<String, HashMap<String, Int>>()
        val delays = HashMap<String, ArrayList<Double>>()
        var lastEnd: Double? = null
        for (e in events) {
            val type = e.optString("type")
            val rule = e.optString("rule", "")
            if (type == "speech_end") lastEnd = e.getDouble("t")
            if (type == "end_of_turn" && lastEnd != null) delays.getOrPut(rule) { ArrayList() } += e.getDouble("t") - lastEnd
            if (type in DECISIONS) {
                val reason = e.optString("reason")
                val key = type + if (reason.isNotEmpty()) " ($reason)" else ""
                val c = counts.getOrPut(rule) { HashMap() }
                c[key] = (c[key] ?: 0) + 1
                if (e.optBoolean("wrong")) c["$key WRONG"] = (c["$key WRONG"] ?: 0) + 1
            }
        }
        for (rule in counts.keys + delays.keys) {
            val d = delays[rule].orEmpty().sorted()
            byRule.put(rule, JSONObject()
                .put("counts", JSONObject(counts[rule].orEmpty() as Map<*, *>))
                .put("turns", d.size)
                .put("response_delay_s_median", if (d.isEmpty()) JSONObject.NULL else d[d.size / 2])
                .put("response_delay_s_mean", if (d.isEmpty()) JSONObject.NULL else d.average()))
        }
        return JSONObject().put("seconds", samples.toDouble() / Audio.SAMPLE_RATE).put("config", config)
            .put("by_rule", byRule).put("events", events.size)
    }

    companion object {
        val DECISIONS = setOf("hold", "end_of_turn", "barge_in", "backchannel")

        /** dir -> dir.zip next to it, for sharing. */
        fun zip(dir: File): File {
            val out = File(dir.parentFile, dir.name + ".zip")
            ZipOutputStream(out.outputStream()).use { z ->
                dir.listFiles()?.sortedBy { it.name }?.forEach { f ->
                    z.putNextEntry(ZipEntry("${dir.name}/${f.name}"))
                    f.inputStream().use { it.copyTo(z) }
                    z.closeEntry()
                }
            }
            return out
        }

        fun array(vararg x: Any?) = JSONArray(x.toList())
    }
}
