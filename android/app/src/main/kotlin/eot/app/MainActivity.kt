package eot.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : ComponentActivity() {
    // live state; the engine posts into it on the main thread
    private var settings by mutableStateOf(LiveSettings())
    private var running by mutableStateOf(false)
    private var state by mutableStateOf(LiveState.IDLE)
    private var pauseS by mutableStateOf(0.0)
    private var message by mutableStateOf("")
    private val decisions = mutableStateListOf<Decision>()
    private var lastSession by mutableStateOf<File?>(null)

    private val engine by lazy {
        LiveEngine(this, object : LiveListener {
            override fun onState(state: LiveState, pauseS: Double) {
                this@MainActivity.state = state
                this@MainActivity.pauseS = pauseS
            }
            override fun onMessage(text: String) { message = text }
            override fun onDecision(d: Decision) {
                val i = decisions.indexOfFirst { it.speechEnd == d.speechEnd }
                if (i >= 0) decisions[i] = d else decisions.add(d)
            }
            override fun onStopped(session: File?) {
                running = false
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                if (session != null) {
                    lastSession = session
                    message = "Saved session ${session.name}"
                }
            }
        })
    }

    private val askMic = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startLive() else message = "Microphone permission is needed."
    }

    @OptIn(ExperimentalMaterial3Api::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val manifest = ModelFiles(this).manifest
        setContent {
            AppTheme {
                var bench by remember { mutableStateOf(false) }
                Scaffold(topBar = {
                    CenterAlignedTopAppBar(
                        title = { Text(if (bench) "Benchmark" else "Turn Bot") },
                        actions = {
                            TextButton(enabled = !running, onClick = { bench = !bench }) {
                                Text(if (bench) "Back" else "Benchmark")
                            }
                        },
                    )
                }) { inner ->
                    if (bench) BenchmarkScreen(Modifier.padding(inner))
                    else LiveScreen(
                        manifest = manifest, settings = settings, running = running, state = state, pauseS = pauseS,
                        message = message, decisions = decisions, canShare = lastSession != null,
                        onSettings = { settings = it; if (running) engine.update(it) },
                        onStart = {
                            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                                == PackageManager.PERMISSION_GRANTED) startLive()
                            else askMic.launch(Manifest.permission.RECORD_AUDIO)
                        },
                        onStop = { engine.stop() },
                        onWrong = { engine.markWrong() },
                        onShare = { lastSession?.let { share(SessionWriter.zip(it), "application/zip") } },
                        modifier = Modifier.padding(inner),
                    )
                }
            }
        }
    }

    private fun startLive() {
        decisions.clear()
        message = ""
        running = true
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine.start(settings)
    }

    override fun onDestroy() {
        engine.stop()
        super.onDestroy()
    }

    @Composable
    private fun BenchmarkScreen(modifier: Modifier) {
        var log by remember { mutableStateOf("Parity with the PC, latency per decision, memory.\n" +
            "Keep the phone plugged in and cool. Takes a few minutes.\n") }
        var busy by remember { mutableStateOf(false) }
        var report by remember { mutableStateOf<File?>(null) }
        val scope = rememberCoroutineScope()

        Column(modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(enabled = !busy, onClick = {
                    busy = true
                    report = null
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    scope.launch {
                        val out = withContext(Dispatchers.Default) {
                            runCatching {
                                Benchmark(this@MainActivity) { line ->
                                    scope.launch(Dispatchers.Main) { log += line + "\n" }
                                }.runAll()
                            }
                        }
                        out.onSuccess { report = it }.onFailure { log += "\nERROR: ${it.stackTraceToString()}\n" }
                        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                        busy = false
                    }
                }) { Text(if (busy) "Running ..." else "Run benchmark") }
                OutlinedButton(enabled = report != null, onClick = { report?.let { share(it, "application/json") } }) {
                    Text("Share report")
                }
            }
            Text(log, fontFamily = FontFamily.Monospace, fontSize = 11.sp,
                modifier = Modifier.verticalScroll(rememberScrollState()))
        }
    }

    private fun share(file: File, type: String) {
        val uri = FileProvider.getUriForFile(this, "eot.app.files", file)
        val send = Intent(Intent.ACTION_SEND).apply {
            this.type = type
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(send, file.name))
    }
}

/** Material 3 with the phone's own colours (Android 12+), light or dark like the system. */
@Composable
private fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val ctx = LocalContext.current
    val scheme = when {
        Build.VERSION.SDK_INT >= 31 -> if (dark) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx)
        dark -> darkColorScheme()
        else -> lightColorScheme()
    }
    MaterialTheme(colorScheme = scheme, content = content)
}
