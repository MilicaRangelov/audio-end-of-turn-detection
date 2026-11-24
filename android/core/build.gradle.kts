import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Plain Kotlin (JVM) module: the turn detector, VAD and scorer, shared by the app and
// by unit tests that run on the PC. ONNX Runtime has the same Java API on Android and
// on the desktop, so the code compiles against the desktop artifact and the app
// supplies onnxruntime-android at run time. org.json is part of Android itself.
plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

val ort = "1.22.0"

dependencies {
    compileOnly("com.microsoft.onnxruntime:onnxruntime:$ort")
    compileOnly("org.json:json:20240303")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:$ort")
    testImplementation("org.json:json:20240303")
    testImplementation("junit:junit:4.13.2")
}

tasks.test {
    // Models + golden clips (scripts/export_mobile.py) and recorded sessions with the
    // expected Python events (scripts/replay_reference.py).
    systemProperty("eot.assets", rootProject.file("app/src/main/assets").absolutePath)
    systemProperty("eot.testdata", rootProject.file("testdata").absolutePath)
    maxHeapSize = "3g"
    testLogging {
        showStandardStreams = true
        events("passed", "failed", "skipped")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
