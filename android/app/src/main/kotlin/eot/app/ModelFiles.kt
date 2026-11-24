package eot.app

import android.content.Context
import eot.core.GoldenSet
import eot.core.Manifest
import java.io.File

/**
 * The assets written by scripts/export_mobile.py. ONNX Runtime opens models from a
 * file path (memory-mapped, no 80 MB byte array on the Java heap), so every asset
 * is copied once to internal storage; a changed size (new export) copies it again.
 */
class ModelFiles(private val context: Context) {
    private val dir = File(context.filesDir, "models").apply { mkdirs() }

    val manifest: Manifest by lazy { Manifest.parse(text("models.json")) }

    fun text(name: String): String = context.assets.open(name).use { it.readBytes().decodeToString() }

    fun path(name: String): String {
        val dst = File(dir, name)
        val size = context.assets.openFd(name).use { it.length }
        if (!dst.exists() || dst.length() != size) {
            context.assets.open(name).use { input -> dst.outputStream().use { input.copyTo(it, 1 shl 20) } }
        }
        return dst.path
    }

    fun golden(): GoldenSet = GoldenSet.parse(text("golden.json"),
        context.assets.open("golden.bin").use { it.readBytes() })
}
