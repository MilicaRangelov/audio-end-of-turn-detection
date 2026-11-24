package eot.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Shadow scoring must see the same audio the deciding model sees: at speech end
 * + 0.2 s the Probe window (for that model's pre-roll) must equal, sample for
 * sample, the window TurnDetector hands the scorer at the first check. Probes must
 * not change any decision either.
 */
class ProbeTest {
    private class Recorder(override var threshold: Double = 0.5, override val preRollS: Double = 0.2) : Scorer {
        val windows = ArrayList<FloatArray>()
        override fun score(audio: FloatArray): Score { windows += audio.copyOf(); return Score(0.1, 0.0, 0.0) }
    }

    @Test
    fun probeWindowEqualsDecisionWindow() {
        val wav = TestFiles.testdata.listFiles { f -> f.name.endsWith(".wav") }?.firstOrNull()
        assumeTrue("no testdata", wav != null)
        val pcm = Wav.read(wav as File)
        val cfg = DetectorConfig(stages = listOf(Stage(0.2, 0.5)), stagedFallbackS = 1.0)

        fun run(probe: Boolean): Triple<List<Event>, Recorder, List<Probe>> {
            val rec = Recorder()
            val vad = SileroVad(TestFiles.env, TestFiles.asset(TestFiles.manifest.vadFile).path)
            val det = TurnDetector(rec, vad, if (probe) cfg.copy(probeDelayS = 0.2) else cfg, Endpoint.STAGED)
            val ev = ArrayList<Event>()
            val probes = ArrayList<Probe>()
            var i = 0
            while (i < pcm.size) { ev += det.push(pcm.copyOfRange(i, minOf(i + 512, pcm.size))); probes += det.drainProbes(); i += 512 }
            ev += det.flush(); probes += det.drainProbes()
            vad.close()
            return Triple(ev, rec, probes)
        }

        val (evA, _, _) = run(probe = false)
        val (evB, rec, probes) = run(probe = true)
        assertEquals("probes changed the decisions", evA.map { it.type to it.sample }, evB.map { it.type to it.sample })

        // every model call (first check) has a probe for the same speech end with identical audio
        val calls = evB.filter { it.p != null }
        assertEquals(calls.size, rec.windows.size)
        val bySe = probes.associateBy { it.speechEnd }
        var compared = 0
        for ((k, e) in calls.withIndex()) {
            val p = bySe[e.speechEnd] ?: continue
            if (p.due != e.sample) continue
            assertTrue("window ${k} differs", p.window(0.2).contentEquals(rec.windows[k]))
            compared++
        }
        println("probes ${probes.size}, model calls ${calls.size}, identical windows $compared")
        assertTrue(compared == calls.size)
    }
}
