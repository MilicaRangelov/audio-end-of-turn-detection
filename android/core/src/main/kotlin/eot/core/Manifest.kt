package eot.core

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class Calibration(val method: String, val scale: Double, val bias: Double, val threshold5fn: Double)

data class Variant(val file: String, val sizeMb: Double, val calibration: Calibration?)

data class ModelEntry(
    val key: String,
    val name: String,
    val kind: String,            // "ours" | "smart-turn"
    val input: String,
    val output: String,
    val outputIsLogit: Boolean,
    val padStart: Boolean,
    val normalize: Boolean,
    val preRollS: Double,
    val threshold: Double,       // starting threshold of the single 0.2 s check
    val variants: Map<String, Variant>,
)

/** models.json written by scripts/export_mobile.py. */
data class Manifest(val models: List<ModelEntry>, val vadFile: String, val raw: JSONObject) {
    fun model(key: String) = models.first { it.key == key }

    companion object {
        fun parse(text: String): Manifest {
            val j = JSONObject(text)
            val models = j.getJSONArray("models")
            val list = (0 until models.length()).map { i ->
                val m = models.getJSONObject(i)
                val vs = m.getJSONObject("variants")
                val variants = vs.keys().asSequence().associateWith { name ->
                    val v = vs.getJSONObject(name)
                    val c = v.optJSONObject("calibration")
                    Variant(
                        v.getString("file"), v.getDouble("size_mb"),
                        c?.let { Calibration(it.getString("method"), it.getDouble("scale"), it.getDouble("bias"),
                                             it.getDouble("threshold_5fn")) },
                    )
                }
                ModelEntry(
                    key = m.getString("key"), name = m.getString("name"), kind = m.getString("kind"),
                    input = m.getString("input"), output = m.getString("output"),
                    outputIsLogit = m.getString("output_kind") == "logit",
                    padStart = m.getString("pad_side") == "start", normalize = m.getBoolean("normalize"),
                    preRollS = m.getDouble("pre_roll_s"), threshold = m.getDouble("threshold"),
                    variants = variants,
                )
            }
            return Manifest(list, j.getJSONObject("vad").getString("file"), j)
        }
    }
}

/** golden.bin + golden.json: unpadded test clips and the PC outputs of every merged file. */
class GoldenSet(val clips: List<FloatArray>, val sources: List<String>, val labels: List<String>,
                val expected: Map<String, DoubleArray>) {
    companion object {
        fun parse(json: String, bin: ByteArray): GoldenSet {
            val j = JSONObject(json)
            val all = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val cs = j.getJSONArray("clips")
            val clips = ArrayList<FloatArray>()
            val sources = ArrayList<String>()
            val labels = ArrayList<String>()
            for (i in 0 until cs.length()) {
                val c = cs.getJSONObject(i)
                val a = FloatArray(c.getInt("length"))
                all.position(c.getInt("offset"))
                all.get(a)
                clips += a
                sources += c.getString("source")
                labels += c.getString("label")
            }
            val ex = j.getJSONObject("expected")
            val expected = ex.keys().asSequence().associateWith { k ->
                val p = ex.getJSONObject(k).getJSONArray("p")
                DoubleArray(p.length()) { p.getDouble(it) }
            }
            return GoldenSet(clips, sources, labels, expected)
        }
    }
}
