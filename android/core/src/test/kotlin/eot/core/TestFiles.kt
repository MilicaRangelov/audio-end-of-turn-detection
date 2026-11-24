package eot.core

import ai.onnxruntime.OrtEnvironment
import java.io.File

object TestFiles {
    val assets = File(System.getProperty("eot.assets") ?: "../app/src/main/assets")
    val testdata = File(System.getProperty("eot.testdata") ?: "../testdata")
    val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    val manifest: Manifest by lazy { Manifest.parse(File(assets, "models.json").readText()) }

    fun asset(name: String): File = File(assets, name).also {
        require(it.exists()) { "missing $it - run scripts/export_mobile.py first" }
    }
}
