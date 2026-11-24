package eot.core

import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
 * The Kotlin scoring path (Window.fit + merged ONNX file + Platt) on the golden
 * clips must give what the merged files give in Python on the PC.
 * fp32: max |dP| < 1e-3 (strict). int8: reported - dynamic int8 quantisation
 * amplifies tiny numeric differences (scripts/export_mobile.py), and the Java
 * onnxruntime may not be the same release as the Python one.
 */
class GoldenTest {
    @Test
    fun goldenClipsMatchPc() {
        val m = TestFiles.manifest
        val golden = GoldenSet.parse(TestFiles.asset("golden.json").readText(), TestFiles.asset("golden.bin").readBytes())
        println("golden: ${golden.clips.size} clips")
        println(String.format("%-18s%12s%12s%8s%10s", "file", "max |dP|", "mean |dP|", "flips", "ms/call"))
        var ok = true
        for (model in m.models) for ((variant, v) in model.variants) {
            val key = "${model.key}-$variant"
            val expected = golden.expected.getValue(key)
            OnnxScorer(TestFiles.env, TestFiles.asset(v.file).path, model, variant).use { sc ->
                sc.score(golden.clips[0]) // warm-up
                val scores = golden.clips.map { sc.score(it) }
                val d = scores.indices.map { abs(scores[it].p - expected[it]) }
                val flips = scores.indices.count { (scores[it].p >= model.threshold) != (expected[it] >= model.threshold) }
                val ms = scores.map { it.ms }.sorted()[scores.size / 2]
                println(String.format("%-18s%12.2e%12.2e%8d%10.1f%s", key, d.max(), d.average(), flips, ms,
                    if (variant == "fp32") "" else "  (int8: reported only)"))
                if (variant == "fp32") ok = ok && d.max() < 1e-3 && flips == 0
            }
        }
        assertTrue("fp32 golden outputs differ from the PC", ok)
    }
}
