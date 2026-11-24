package eot.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.Build
import android.os.Debug
import eot.core.Audio
import eot.core.OnnxScorer
import eot.core.SileroVad
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

/**
 * M4: what the thesis needs about the phone, in numbers.
 *  1. parity   golden clips through every merged file (threads 1) vs the PC outputs
 *              fp32 must match to 1e-3; int8 is reported (int8 jitter, see export_mobile.py)
 *  2. latency  one decision = padding + front-end + model + calibration, per file and
 *              thread count, p50 / p90 / p99 over golden clips x repeats; plus the
 *              front-end alone and one VAD frame
 *  3. memory   process PSS before and after loading each model; APK size
 * Writes bench-<time>.json to the app's external files folder (shared from the screen).
 */
class Benchmark(private val context: Context, private val log: (String) -> Unit) {
    private val files = ModelFiles(context)
    private val env = OrtEnvironment.getEnvironment()

    fun runAll(threadsList: List<Int> = listOf(1, 2, 4), repeats: Int = 3): File {
        val report = JSONObject()
        report.put("device", device())
        log("Device: ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, " +
            "${Runtime.getRuntime().availableProcessors()} cores")
        val apk = File(context.applicationInfo.sourceDir).length() / 1e6
        report.put("apk_mb", apk)
        log(String.format("APK %.1f MB", apk))

        log("Copying models ...")
        val m = files.manifest
        val golden = files.golden()
        log("${golden.clips.size} golden clips")

        // 1. parity
        log("\n1. PARITY vs PC (threads 1)")
        val parity = JSONObject()
        for (model in m.models) for ((variant, v) in model.variants) {
            val key = "${model.key}-$variant"
            val expected = golden.expected.getValue(key)
            OnnxScorer(env, files.path(v.file), model, variant, threads = 1).use { sc ->
                val p = golden.clips.map { sc.score(it).p }
                val d = p.indices.map { abs(p[it] - expected[it]) }
                val flips = p.indices.count { (p[it] >= model.threshold) != (expected[it] >= model.threshold) }
                val pass = variant != "fp32" || (d.max() < 1e-3 && flips == 0)
                parity.put(key, JSONObject().put("max_abs_dp", d.max()).put("mean_abs_dp", d.average())
                    .put("flips", flips).put("pass", pass))
                log(String.format("  %-16s max|dP| %.1e  mean %.1e  flips %d  %s", key, d.max(), d.average(), flips,
                    if (variant == "fp32") (if (pass) "OK" else "FAIL") else "(int8, reported)"))
            }
        }
        report.put("parity", parity)

        // 2 + 3. latency and memory
        log("\n2. LATENCY per decision (ms)")
        val lat = JSONArray()
        for (model in m.models) for ((variant, v) in model.variants) for (threads in threadsList) {
            System.gc()
            val pssBefore = Debug.getPss() / 1024.0
            val t0 = System.nanoTime()
            OnnxScorer(env, files.path(v.file), model, variant, threads).use { sc ->
                val loadMs = (System.nanoTime() - t0) / 1e6
                val pssAfter = Debug.getPss() / 1024.0
                repeat(3) { sc.score(golden.clips[it % golden.clips.size]) } // warm-up
                val ms = ArrayList<Double>()
                repeat(repeats) { for (c in golden.clips) ms += sc.score(c).ms }
                val s = stats(ms)
                lat.put(JSONObject().put("file", v.file).put("model", model.key).put("variant", variant)
                    .put("threads", threads).put("load_ms", loadMs).put("pss_mb_before", pssBefore)
                    .put("pss_mb_loaded", pssAfter).put("calls", ms.size).put("ms", s))
                log(String.format("  %-16s t=%d  p50 %6.1f  p90 %6.1f  p99 %6.1f   (+%.0f MB, load %.0f ms)",
                    "${model.key}-$variant", threads, s.getDouble("p50"), s.getDouble("p90"), s.getDouble("p99"),
                    pssAfter - pssBefore, loadMs))
            }
        }
        report.put("latency", lat)

        log("\n   front-end alone (log-mel in ONNX)")
        val fe = JSONArray()
        for (threads in threadsList) {
            val s = frontend(files.path(m.raw.getJSONObject("frontend").getString("file")), threads, golden.clips, repeats)
            fe.put(JSONObject().put("threads", threads).put("ms", s))
            log(String.format("  frontend         t=%d  p50 %6.1f  p90 %6.1f  p99 %6.1f", threads,
                s.getDouble("p50"), s.getDouble("p90"), s.getDouble("p99")))
        }
        report.put("frontend", fe)

        SileroVad(env, files.path(m.vadFile)).use { vad ->
            val frame = FloatArray(Audio.VAD_FRAME)
            val ms = ArrayList<Double>()
            var k = 0
            for (c in golden.clips) {
                var i = 0
                while (i + Audio.VAD_FRAME <= c.size && ms.size < 3000) {
                    System.arraycopy(c, i, frame, 0, Audio.VAD_FRAME)
                    val t = System.nanoTime()
                    vad.process(frame)
                    if (k++ >= 20) ms += (System.nanoTime() - t) / 1e6
                    i += Audio.VAD_FRAME
                }
            }
            val s = stats(ms)
            report.put("vad", JSONObject().put("frames", ms.size).put("ms", s))
            log(String.format("  VAD frame (32 ms audio)  p50 %.2f  p99 %.2f ms", s.getDouble("p50"), s.getDouble("p99")))
        }

        report.put("created", SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date()))
        val out = File(context.getExternalFilesDir(null),
            "bench-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date()) + ".json")
        out.writeText(report.toString(1))
        log("\nSaved ${out.name}")
        return out
    }

    private fun frontend(path: String, threads: Int, clips: List<FloatArray>, repeats: Int): JSONObject {
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads); setInterOpNumThreads(1) }
        env.createSession(path, opts).use { s ->
            val buf = FloatArray(Audio.WINDOW_SAMPLES)
            val ms = ArrayList<Double>()
            repeat(repeats + 1) { r ->
                for (c in clips) {
                    eot.core.Window.fit(c, padStart = true, normalize = false, out = buf)
                    val t = System.nanoTime()
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, buf.size.toLong())).use { x ->
                        s.run(mapOf("audio" to x)).close()
                    }
                    if (r > 0) ms += (System.nanoTime() - t) / 1e6
                }
            }
            return stats(ms)
        }
    }

    private fun stats(ms: List<Double>): JSONObject {
        val s = ms.sorted()
        fun q(p: Double) = s[((s.size - 1) * p).toInt()]
        return JSONObject().put("p50", q(0.5)).put("p90", q(0.9)).put("p99", q(0.99))
            .put("mean", s.average()).put("min", s.first()).put("max", s.last())
    }

    private fun device() = JSONObject().apply {
        put("manufacturer", Build.MANUFACTURER)
        put("model", Build.MODEL)
        put("device", Build.DEVICE)
        put("android", Build.VERSION.RELEASE)
        put("sdk", Build.VERSION.SDK_INT)
        put("cores", Runtime.getRuntime().availableProcessors())
        put("abi", Build.SUPPORTED_ABIS.joinToString())
        if (Build.VERSION.SDK_INT >= 31) {
            put("soc_manufacturer", Build.SOC_MANUFACTURER)
            put("soc_model", Build.SOC_MODEL)
        }
        put("hardware", Build.HARDWARE)
    }
}
