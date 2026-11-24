package eot.app

import ai.onnxruntime.OrtEnvironment
import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.os.Build
import android.os.Handler
import android.os.Looper
import eot.core.Audio
import eot.core.DetectorConfig
import eot.core.Endpoint
import eot.core.Event
import eot.core.OnnxScorer
import eot.core.Probe
import eot.core.SileroVad
import eot.core.Stage
import eot.core.TurnDetector
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.random.Random

/** Who decides that the user has finished. */
enum class Mode(val label: String, val key: String?) {
    SILENCE("Silence", null), PAUC("Tiny", "pauc"), BASE("Base", "base"), SMART("smart-turn", "smart-turn")
}

/** Everything the user can change; all of it also while the bot runs. */
data class LiveSettings(
    val mode: Mode = Mode.PAUC,
    val thresholds: Map<String, Double> = emptyMap(), // model key -> threshold of the 0.2 s check
    val fallbackS: Double = 1.0,                       // model rules: answer anyway after this much silence
    val silenceS: Double = 0.7,                        // silence rule: answer after this much silence
) {
    val rule: String get() = mode.key?.let { "staged:$it" } ?: "silence"
}

enum class LiveState { IDLE, PREPARING, LISTENING, USER, PAUSE, BOT }

/** One decision, shown as one row. */
data class Decision(
    val speechEnd: Long,
    val kind: String,                     // end_of_turn | hold | barge_in | backchannel
    val reason: String,
    val afterS: Double,                   // decision time - speech end
    val mode: Mode,
    val p: Double?,                       // P of the deciding model (null: silence rule / fallback)
    val others: Map<String, Double> = emptyMap(), // P of the other models at the same moment
    val wrong: Boolean = false,
    val reply: String? = null,
)

interface LiveListener {
    fun onState(state: LiveState, pauseS: Double)
    fun onDecision(d: Decision)
    fun onMessage(text: String)
    fun onStopped(session: File?)
}

/**
 * The live voice bot (M5): mic 16 kHz -> TurnDetector (Silero VAD + the deciding
 * model) -> canned reply / stop on barge-in. Same reactions as scripts/turn_bot.py.
 *
 * Echo: the phone's own speaker is heard by its microphone, so the bot would barge
 * in on itself. The mic is opened as VOICE_COMMUNICATION (the phone's hardware echo
 * canceller) and the bot plays as a voice call to the loudspeaker, which is the
 * pairing the canceller needs to know what to remove.
 *
 * At every speech end + 0.2 s the other models score the same audio on a second
 * thread (after the decision, so it never delays it); their P is shown and logged.
 */
class LiveEngine(private val context: Context, private val listener: LiveListener) {
    private val main = Handler(Looper.getMainLooper())
    private val files = ModelFiles(context)
    private val env = OrtEnvironment.getEnvironment()
    private val running = AtomicBoolean(false)
    private val pending = AtomicReference<LiveSettings?>(null)
    private val wrongRequest = AtomicBoolean(false)

    val isRunning get() = running.get()

    fun start(settings: LiveSettings) {
        if (!running.compareAndSet(false, true)) return
        Thread({
            var failed = false
            runCatching { loop(settings) }.onFailure { e ->
                failed = true
                post { listener.onMessage("Error: ${e.message}") }
            }
            running.set(false)
            if (failed) post { listener.onStopped(null) }
        }, "eot-audio").apply { priority = Thread.MAX_PRIORITY; start() }
    }

    fun stop() { running.set(false) }
    fun update(settings: LiveSettings) { pending.set(settings) }
    fun markWrong() { wrongRequest.set(true) }

    private fun post(f: () -> Unit) { main.post(f) }

    /** Threads per model (phone benchmark: Base stable at 2, the Tiny-size models fastest at 4). */
    private fun threadsFor(key: String) = if (key == "base") 2 else 4

    @SuppressLint("MissingPermission") // checked by the activity before start
    private fun loop(initial: LiveSettings) {
        var s = initial
        val manifest = files.manifest
        post { listener.onState(LiveState.PREPARING, 0.0) }
        val replies = BotVoice.prepare(context, "en") { }
        val short = replies.filter { !it.long }
        val long = replies.filter { it.long }

        val deciders = manifest.models.associate { m ->
            m.key to OnnxScorer(env, files.path(m.variants.getValue("int8").file), m, "int8", threadsFor(m.key))
        }
        val shadows = manifest.models.associate { m ->
            m.key to OnnxScorer(env, files.path(m.variants.getValue("int8").file), m, "int8", 2)
        }
        val shadowExec = Executors.newSingleThreadExecutor()
        val vad = SileroVad(env, files.path(manifest.vadFile))
        val cfg = DetectorConfig(stages = listOf(Stage(0.2, 0.5)), stagedFallbackS = s.fallbackS, silenceS = s.silenceS,
                                 probeDelayS = 0.2)
        val det = TurnDetector(deciders.getValue("pauc"), vad, cfg, Endpoint.STAGED)

        fun threshold(key: String) = s.thresholds[key] ?: manifest.model(key).threshold
        fun apply(ns: LiveSettings) {
            s = ns
            det.setSilence(ns.silenceS)
            val key = ns.mode.key
            if (key == null) det.endpoint = Endpoint.SILENCE
            else {
                det.scorer = deciders.getValue(key)
                det.setStages(listOf(Stage(0.2, threshold(key))), ns.fallbackS)
                det.endpoint = Endpoint.STAGED
            }
        }
        apply(s)

        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val config = JSONObject().put("app", "eot.app 0.2").put("mic", "VOICE_COMMUNICATION + AEC")
            .put("start_rule", s.rule).put("fallback_s", s.fallbackS).put("silence_s", s.silenceS)
            .put("thresholds", JSONObject(manifest.models.associate { it.key to threshold(it.key) }))
            .put("device", Build.MODEL)
        val writer = SessionWriter(File(context.getExternalFilesDir("sessions"), stamp), config)

        // --- audio in/out with echo cancellation
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val oldMode = am.mode
        am.mode = AudioManager.MODE_IN_COMMUNICATION
        routeToSpeakerOrHeadset(am)
        val bot = BotPlayer(communication = true)
        val minBuf = AudioRecord.getMinBufferSize(Audio.SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, Audio.SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
                              AudioFormat.ENCODING_PCM_FLOAT, maxOf(minBuf, Audio.SAMPLE_RATE * 4 * 2))
        check(rec.state == AudioRecord.STATE_INITIALIZED) { "microphone could not be opened" }
        val aec = if (AcousticEchoCanceler.isAvailable())
            AcousticEchoCanceler.create(rec.audioSessionId)?.apply { enabled = true } else null
        writer.log(JSONObject().put("type", "info").put("t", 0.0).put("aec", aec?.enabled ?: false))

        val decisions = HashMap<Long, Decision>()
        fun publish(se: Long, f: (Decision?) -> Decision?) {
            val d = synchronized(decisions) { f(decisions[se])?.also { decisions[se] = it } } ?: return
            post { listener.onDecision(d) }
        }
        var lastDecision: Pair<JSONObject, Long>? = null
        var replyDue = false
        var replyFor: Long? = null
        val rng = Random(0)
        val chunk = FloatArray(Audio.VAD_FRAME)
        var lastState: LiveState? = null
        var lastStateAt = 0L

        fun log(type: String, t: Double, extra: JSONObject.() -> Unit = {}) =
            writer.log(JSONObject().put("type", type).put("t", t).put("rule", s.rule)
                .put("endpoint", if (s.mode.key == null) "silence" else "staged").apply(extra))

        rec.startRecording()
        try {
            while (running.get()) {
                val n = rec.read(chunk, 0, chunk.size, AudioRecord.READ_BLOCKING)
                if (n <= 0) continue
                pending.getAndSet(null)?.let { apply(it) }
                val now = det.n
                if (wrongRequest.getAndSet(false)) lastDecision?.let { (json, se) ->
                    json.put("wrong", true)
                    publish(se) { it?.copy(wrong = true) }
                }
                if (bot.tick()) log("bot_stop", now.toDouble() / Audio.SAMPLE_RATE) {
                    put("reason", "done"); put("text", bot.current?.text)
                }
                if (replyDue) {
                    replyDue = false
                    val r = if (rng.nextDouble() < 0.6) long.random(rng) else short.random(rng)
                    bot.say(r)
                    writer.botStart(now, r.pcm16k)
                    log("bot_start", now.toDouble() / Audio.SAMPLE_RATE) {
                        put("reason", if (r.long) "long" else "short"); put("text", r.text)
                    }
                    replyFor?.let { se -> publish(se) { it?.copy(reply = r.text) } }
                }
                det.botSpeaking = bot.playing

                val block = if (n == chunk.size) chunk else chunk.copyOf(n)
                writer.audio(block)
                for (e in det.push(block)) {
                    val json = log(e.type, e.t) { eventFields(e) }
                    val se = e.speechEnd
                    if (e.type in SessionWriter.DECISIONS && se != null) {
                        lastDecision = json to se
                        val mode = s.mode
                        publish(se) { old ->
                            Decision(se, e.type, e.reason, (e.sample - se).toDouble() / Audio.SAMPLE_RATE, mode,
                                     e.p ?: old?.p, old?.others.orEmpty(), old?.wrong ?: false, old?.reply)
                        }
                    }
                    // Only a normally ended turn gets an answer; after a barge-in the bot
                    // goes quiet and listens (turn_bot.py, live sessions 2026-10-16).
                    if (e.type == "end_of_turn") { replyDue = true; replyFor = se }
                    if (e.type == "barge_in") {
                        replyDue = false
                        bot.stop()
                        writer.botStop(det.n)
                        log("bot_stop", det.n.toDouble() / Audio.SAMPLE_RATE) {
                            put("reason", "barge_in"); put("text", bot.current?.text)
                        }
                    }
                }
                for (p in det.drainProbes()) {
                    val active = s.mode.key
                    shadowExec.execute { scoreShadows(p, active, shadows, writer, ::publish) }
                }

                val state = when {
                    bot.playing -> LiveState.BOT
                    det.isInSpeech -> LiveState.USER
                    det.pauseSinceS != null -> LiveState.PAUSE
                    else -> LiveState.LISTENING
                }
                val wall = System.nanoTime()
                if (state != lastState || (state == LiveState.PAUSE && wall - lastStateAt > 100_000_000L)) {
                    lastState = state
                    lastStateAt = wall
                    val pause = det.pauseSinceS?.let { det.nowS - it } ?: 0.0
                    post { listener.onState(state, pause) }
                }
            }
        } finally {
            rec.stop(); rec.release(); aec?.release()
            bot.stop()
            if (Build.VERSION.SDK_INT >= 31) {
                am.clearCommunicationDevice()
            } else {
                @Suppress("DEPRECATION")
                am.isSpeakerphoneOn = false
            }
            am.mode = oldMode
            shadowExec.shutdown()
            shadowExec.awaitTermination(5, TimeUnit.SECONDS)
            val dir = writer.close()
            (deciders.values + shadows.values).forEach { it.close() }
            vad.close()
            post { listener.onState(LiveState.IDLE, 0.0); listener.onStopped(dir) }
        }
    }

    /** A voice call goes to the earpiece by default: send it to a headset if one is connected, else the loudspeaker. */
    private fun routeToSpeakerOrHeadset(am: AudioManager) {
        val headsets = setOf(AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
                             AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_USB_HEADSET, 26 /* BLE headset */)
        if (Build.VERSION.SDK_INT >= 31) {
            val devices = am.availableCommunicationDevices
            val target = devices.firstOrNull { it.type in headsets }
                ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
            target?.let { am.setCommunicationDevice(it) }
        } else {
            val hasHeadset = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).any { it.type in headsets }
            @Suppress("DEPRECATION")
            am.isSpeakerphoneOn = !hasHeadset
        }
    }

    private fun scoreShadows(p: Probe, active: String?, shadows: Map<String, OnnxScorer>, writer: SessionWriter,
                             publish: (Long, (Decision?) -> Decision?) -> Unit) {
        val ps = JSONObject()
        val result = HashMap<String, Double>()
        for ((key, sc) in shadows) {
            if (key == active) continue
            val score = sc.score(p.window(sc.preRollS))
            result[key] = score.p
            ps.put(key, JSONObject().put("p", score.p).put("compute_ms", score.ms))
        }
        writer.log(JSONObject().put("type", "probe").put("t", p.due.toDouble() / Audio.SAMPLE_RATE)
            .put("speech_end_t", p.speechEnd.toDouble() / Audio.SAMPLE_RATE).put("models", ps))
        // attach to the decision for this pause; if the decision comes later (silence rule), keep it until then
        publish(p.speechEnd) { old ->
            old?.copy(others = old.others + result)
                ?: Decision(p.speechEnd, "", "", 0.0, Mode.SILENCE, null, result)
        }
    }

    private fun JSONObject.eventFields(e: Event) {
        e.p?.let { put("p", it) }
        e.computeMs?.let { put("compute_ms", it) }
        put("reason", e.reason)
        e.speechS?.let { put("speech_s", it) }
        put("bot_speaking", e.botSpeaking)
        e.speechEnd?.let { put("speech_end_t", it.toDouble() / Audio.SAMPLE_RATE) }
    }
}
