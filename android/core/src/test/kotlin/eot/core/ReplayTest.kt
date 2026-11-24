package eot.core

import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/**
 * Recorded sessions replayed through the Kotlin TurnDetector must give exactly the
 * events the Python TurnDetector gave (scripts/replay_reference.py): same types,
 * same sample-exact times, same reasons, same speech durations, P within 1e-3.
 * Rules: classic silence, our model (pauc / base fp32, single 0.2 s check +
 * 1.0 s fallback), and the barge-in path (bot speaking throughout).
 */
class ReplayTest {
    private data class Ref(val type: String, val t: Double, val p: Double?, val reason: String, val speechS: Double?)

    @Test
    fun sessionsMatchPython() {
        val files = TestFiles.testdata.listFiles { f -> f.name.endsWith(".json") }?.sortedBy { it.name }.orEmpty()
        assumeTrue("no testdata - run scripts/replay_reference.py", files.isNotEmpty())
        val audio = HashMap<String, FloatArray>()
        val scorers = HashMap<String, OnnxScorer>()
        var ok = true
        for (f in files) {
            val session = f.name.substringBefore('.')
            val j = JSONObject(f.readText())
            val c = j.getJSONObject("config")
            val pcm = audio.getOrPut(session) { Wav.read(File(TestFiles.testdata, "$session.wav")) }

            val endpoint = Endpoint.of(c.getString("endpoint"))
            val stages = c.getJSONArray("stages")
            val cfg = DetectorConfig(
                stages = if (stages.length() > 0) listOf(Stage(0.2, stages.getJSONArray(0).getDouble(1)))
                         else listOf(Stage(0.2, 0.5)),
                stagedFallbackS = c.getDouble("staged_fallback_s"),
            )
            val scorer = if (c.isNull("app_model")) null else {
                val (key, variant) = c.getString("app_model").split("-")
                scorers.getOrPut("$key-$variant") {
                    val model = TestFiles.manifest.model(key)
                    OnnxScorer(TestFiles.env, TestFiles.asset(model.variants.getValue(variant).file).path, model, variant)
                }
            }
            val vad = SileroVad(TestFiles.env, TestFiles.asset(TestFiles.manifest.vadFile).path)
            val det = TurnDetector(scorer, vad, cfg, endpoint)
            det.botSpeaking = c.getBoolean("bot_speaking")
            val chunk = c.getInt("chunk")
            val got = ArrayList<Event>()
            var i = 0
            while (i < pcm.size) {
                got += det.push(pcm.copyOfRange(i, minOf(i + chunk, pcm.size)))
                i += chunk
            }
            got += det.flush()
            vad.close()

            val ev = j.getJSONArray("events")
            val ref = (0 until ev.length()).map {
                val e = ev.getJSONObject(it)
                Ref(e.getString("type"), e.getDouble("t"), if (e.isNull("p")) null else e.getDouble("p"),
                    e.getString("reason"), if (e.isNull("speech_s")) null else e.getDouble("speech_s"))
            }
            val mismatch = firstMismatch(ref, got)
            val maxDp = ref.indices.mapNotNull { k ->
                val a = ref[k].p
                val b = got.getOrNull(k)?.p
                if (a != null && b != null) abs(a - b) else null
            }.maxOrNull() ?: 0.0
            println(String.format("%-36s %4d events (python %4d)  max |dP| %.1e  %s", f.name, got.size, ref.size, maxDp,
                mismatch ?: "same"))
            if (mismatch != null) ok = false
        }
        scorers.values.forEach { it.close() }
        assertTrue("Kotlin events differ from Python", ok)
    }

    private fun firstMismatch(ref: List<Ref>, got: List<Event>): String? {
        for (k in 0 until minOf(ref.size, got.size)) {
            val r = ref[k]
            val g = got[k]
            val same = r.type == g.type && abs(r.t - g.t) < 1e-9 && r.reason == g.reason &&
                close(r.speechS, g.speechS, 1e-6) && close(r.p, g.p, 1e-3)
            if (!same) return "DIFFERS at event $k: python $r vs kotlin ${g.line()}"
        }
        return if (ref.size != got.size) "DIFFERS in count" else null
    }

    private fun close(a: Double?, b: Double?, tol: Double): Boolean =
        if (a == null || b == null) a == null && b == null else abs(a - b) < tol
}
