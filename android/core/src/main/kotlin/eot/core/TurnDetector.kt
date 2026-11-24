package eot.core

import java.math.BigDecimal
import java.math.RoundingMode
import java.util.Random
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong

/**
 * One turn event - eot.runtime.Event. [sample] is the exact stream position;
 * [t] is it in seconds rounded to 3 decimals, as Python reports it.
 */
data class Event(
    val type: String,             // speech_start | speech_end | hold | end_of_turn | resume | barge_in | backchannel | noise
    val sample: Long,
    val t: Double,
    val p: Double? = null,
    val computeMs: Double? = null,
    val reason: String = "",      // eot | eot@0.5s | check@0.5s | fallback | duration | silence
    val speechS: Double? = null,
    val botSpeaking: Boolean = false,
    /** For decisions: the speech end the decision is about (not in the Python Event). */
    val speechEnd: Long? = null,
) {
    fun line(): String = buildString {
        append(String.format("[%7.2fs] %-12s", t, type))
        p?.let { append(String.format(" P=%.2f", it)) }
        if (reason.isNotEmpty()) append(" ($reason)")
        speechS?.let { append(String.format(" speech %.2fs", it)) }
        computeMs?.let { append(String.format(" %.0f ms", it)) }
        if (botSpeaking) append(" [bot speaking]")
    }
}

/**
 * Audio of the current turn captured [DetectorConfig.probeDelayS] after a speech
 * end, for shadow scoring (models that do not decide, only get logged). Not part
 * of the Python runtime and never changes a decision.
 */
class Probe(val speechEnd: Long, val due: Long, private val audio: FloatArray, private val turnStartInAudio: Int) {
    /** The turn plus [preRollS] before it, as TurnDetector would give that model. */
    fun window(preRollS: Double): FloatArray {
        val lo = max(0, turnStartInAudio - (preRollS * Audio.SAMPLE_RATE).toInt())
        return audio.copyOfRange(lo, audio.size)
    }
}

/**
 * Streaming end-of-turn detector: a line-by-line port of eot.runtime.TurnDetector.
 * Push audio, get events. Not thread-safe: call from one thread.
 * Verified against Python on recorded sessions (core/src/test: ReplayTest).
 */
class TurnDetector(
    var scorer: Scorer?,
    private val vad: Vad,
    private val cfg: DetectorConfig = DetectorConfig(),
    endpoint: Endpoint = Endpoint.MODEL,
) {
    var endpoint: Endpoint = endpoint
        set(value) {
            require(value == Endpoint.SILENCE || scorer != null) { "endpoint $value needs a scorer" }
            field = value
        }
    var botSpeaking = false

    private val sr = Audio.SAMPLE_RATE
    private fun samples(s: Double) = (s * sr).roundToLong()   // Python int(round(x * SAMPLE_RATE))
    private var stages = cfg.stages.map { samples(it.delayS) to it.threshold }
    private var stagedFallback = samples(cfg.stagedFallbackS)
    private val delay = samples(cfg.delayS)
    private val fallback = samples(cfg.fallbackS)
    private var silence = samples(cfg.silenceS)
    private val classicBarge = samples(cfg.classicBargeInS)
    private val bargeMin = samples(cfg.bargeInMinS)
    private val minTurn = samples(cfg.minTurnS)
    private val bufferLen = (cfg.bufferS * sr).toInt()
    private val probeDelay = cfg.probeDelayS?.let { samples(it) }
    private val rng = Random(0)

    init {
        require(endpoint == Endpoint.SILENCE || scorer != null) { "endpoint $endpoint needs a scorer" }
        require(stagedFallback > stages.last().first) { "staged fallback must come after the last check" }
    }

    // ring buffer: buf[0 until bufSize] holds stream samples bufStart until bufStart + bufSize
    private var buf = FloatArray(bufferLen + 16_000)
    private var bufSize = 0
    private var bufStart = 0L
    var n = 0L
        private set
    private var vadPos = 0L

    // _State
    private var inSpeech = false
    private var turnOpen = false
    private var turnStart = 0L
    private var segStart = 0L
    private var speechEnd: Long? = null
    private var stage = 0
    private var held = false
    private var barged = false
    private var speechFrames = 0
    private var probedEnd: Long? = null
    private val probes = ArrayList<Probe>()

    fun reset() {
        vad.reset()
        bufSize = 0; bufStart = 0; n = 0; vadPos = 0
        inSpeech = false; turnOpen = false; turnStart = 0; segStart = 0; speechEnd = null
        stage = 0; held = false; barged = false; speechFrames = 0; probedEnd = null
        probes.clear()
    }

    val nowS: Double get() = n.toDouble() / sr
    val isInSpeech: Boolean get() = inSpeech
    /** Stream time the current undecided/held pause started, else null. */
    val pauseSinceS: Double? get() = speechEnd?.let { it.toDouble() / sr }

    /** Replace the staged checks and optionally the fallback (sliders); takes effect from the next check. */
    fun setStages(newStages: List<Stage>, fallbackS: Double? = null) {
        val st = newStages.map { samples(it.delayS) to it.threshold }
        val fb = fallbackS?.let { samples(it) } ?: stagedFallback
        require(st.isNotEmpty() && fb > st.last().first) { "staged fallback must come after the last check" }
        stages = st
        stagedFallback = fb
    }

    /** Classic rule: seconds of silence that end a turn. */
    fun setSilence(seconds: Double) { silence = samples(seconds) }

    val currentStages: List<Stage> get() = stages.map { Stage(it.first.toDouble() / sr, it.second) }

    /** Probes captured since the last call. */
    fun drainProbes(): List<Probe> = ArrayList(probes).also { probes.clear() }

    // -- helpers

    private fun t(sample: Long) = sample.toDouble() / sr
    private fun round3(x: Double) = BigDecimal(x).setScale(3, RoundingMode.HALF_EVEN).toDouble()

    private fun event(type: String, sample: Long, p: Double? = null, ms: Double? = null,
                      reason: String = "", speechS: Double? = null, se: Long? = null) =
        Event(type, sample, round3(t(sample)), p, ms, reason, speechS, botSpeaking, se)

    /** The (up to) 8 s of audio ending exactly at sample [end]. */
    private fun window(end: Long): FloatArray {
        val lo = max(bufStart, end - 8L * sr)
        return buf.copyOfRange((lo - bufStart).toInt(), (end - bufStart).toInt())
    }

    private fun append(chunk: FloatArray) {
        if (bufSize + chunk.size > buf.size) buf = buf.copyOf(bufSize + chunk.size)
        System.arraycopy(chunk, 0, buf, bufSize, chunk.size)
        bufSize += chunk.size
        n += chunk.size
        if (bufSize > bufferLen) {
            val drop = bufSize - bufferLen
            System.arraycopy(buf, drop, buf, 0, bufferLen)
            bufSize = bufferLen
            bufStart += drop
        }
    }

    // -- main entry

    fun push(chunk: FloatArray): List<Event> {
        append(chunk)
        val events = ArrayList<Event>()
        val frame = FloatArray(Audio.VAD_FRAME)
        while (vadPos + Audio.VAD_FRAME <= n) {
            val frameStart = vadPos
            System.arraycopy(buf, (frameStart - bufStart).toInt(), frame, 0, Audio.VAD_FRAME)
            vadPos += Audio.VAD_FRAME
            // Decisions due inside this frame are taken BEFORE its VAD result, at
            // the exact sample - the audio up to there is already buffered.
            val now = min(vadPos, n)
            captureProbe(now)
            events += timers(now)
            val speech = vad.process(frame).active
            events += onFrame(speech, frameStart, vadPos)
        }
        return events
    }

    private fun captureProbe(now: Long) {
        val pd = probeDelay ?: return
        val se = speechEnd ?: return
        if (inSpeech || probedEnd == se || now < se + pd) return
        probedEnd = se
        val due = se + pd
        val w = window(due)
        val turnInW = (turnStart - (due - w.size)).toInt()
        probes += Probe(se, due, w, max(0, turnInW))
    }

    private fun onFrame(speech: Boolean, start: Long, end: Long): List<Event> {
        val ev = ArrayList<Event>(2)
        if (speech) {
            speechFrames += 1
            if (!inSpeech && speechFrames >= cfg.minSpeechFrames) {
                inSpeech = true
                val seg = start - (cfg.minSpeechFrames - 1) * Audio.VAD_FRAME
                ev += if (speechEnd != null) event("resume", seg) else event("speech_start", seg)
                if (!turnOpen) { turnOpen = true; turnStart = seg }
                segStart = seg
                speechEnd = null; stage = 0; held = false; barged = false
            }
            val bm = if (endpoint == Endpoint.SILENCE) classicBarge else bargeMin
            if (inSpeech && botSpeaking && !barged && end - segStart >= bm) {
                barged = true
                ev += event("barge_in", end, reason = "duration", speechS = t(end - segStart))
            }
        } else {
            speechFrames = 0
            if (inSpeech) {
                inSpeech = false
                speechEnd = start; stage = 0
                ev += event("speech_end", start, speechS = t(start - segStart))
            }
        }
        return ev
    }

    /** (delay samples, threshold) per check, and the fallback, for the current rule. */
    private fun checks(): Pair<List<Pair<Long, Double>>, Long> = when (endpoint) {
        Endpoint.SILENCE -> listOf(silence to 0.0) to 0L
        Endpoint.STAGED -> stages to stagedFallback
        Endpoint.MODEL -> listOf(delay to scorer!!.threshold) to fallback
    }

    private fun timers(now: Long): List<Event> {
        val se = speechEnd
        if (inSpeech || se == null) return emptyList()
        val (checks, fb) = checks()
        val k = stage
        if (k < checks.size && now >= se + checks[k].first) {
            val due = se + checks[k].first
            stage += 1
            val seg = se - segStart
            if (k == 0 && turnStart == segStart && seg < minTurn) {
                // A lone short sound opened this "turn": ignore it, no model call.
                turnOpen = false; speechEnd = null
                return listOf(event("noise", due, speechS = t(seg), se = se))
            }
            if (endpoint == Endpoint.SILENCE) return decideSilence(due, seg)
            if (k > 0 && botSpeaking && !barged) return emptyList() // barge-in is decided at the first check only
            val sc = scorer!!
            var w = window(due)
            if (!cfg.fullWindow) {
                // Only the current turn, as in training: the scorer pads the rest with zeros.
                val pre = (sc.preRollS * sr).toInt()
                val keep = due - max(bufStart, turnStart - pre)
                if (keep < w.size) w = w.copyOfRange(w.size - keep.toInt(), w.size)
            }
            if (cfg.comfortNoise > 0) for (i in w.indices) w[i] += (rng.nextGaussian() * cfg.comfortNoise).toFloat()
            val s = sc.score(w)
            // Barge-in keeps the deployed threshold it was evaluated with.
            val threshold = if (botSpeaking && !barged) sc.threshold else checks[k].second
            val end = s.p >= threshold
            if (botSpeaking && !barged) {
                val segS = t(se - segStart)
                val e = if (end) {
                    // The user said something complete over the bot: the bot stops.
                    turnOpen = false
                    event("barge_in", due, s.p, s.ms, "eot", segS, se)
                } else {
                    // A backchannel is not a turn: drop it, the bot keeps the floor.
                    if (turnStart == segStart) turnOpen = false
                    event("backchannel", due, s.p, s.ms, speechS = segS, se = se)
                }
                speechEnd = null
                return listOf(e)
            }
            val turn = t(se - turnStart)
            val reason = if (k == 0) "eot" else "eot@${fmtG(checks[k].first.toDouble() / sr)}s"
            return if (end) {
                turnOpen = false; speechEnd = null; held = false
                listOf(event("end_of_turn", due, s.p, s.ms, reason, turn, se))
            } else {
                held = true
                listOf(event("hold", due, s.p, s.ms, if (k == 0) "" else reason.replace("eot", "check"), turn, se))
            }
        } else if (held && k >= checks.size && now >= se + fb) {
            turnOpen = false; speechEnd = null; held = false
            return listOf(event("end_of_turn", se + fb, reason = "fallback", speechS = t(se - turnStart), se = se))
        }
        return emptyList()
    }

    /** Classic rule: silence_s of silence ended the turn (or the short segment). */
    private fun decideSilence(due: Long, seg: Long): List<Event> {
        held = false
        val se = speechEnd!!
        if (botSpeaking && !barged) {
            // Too short to have stopped the bot: it keeps talking.
            if (turnStart == segStart) turnOpen = false
            speechEnd = null
            return listOf(event("backchannel", due, reason = "silence", speechS = t(seg), se = se))
        }
        val turn = t(se - turnStart)
        turnOpen = false; speechEnd = null
        return listOf(event("end_of_turn", due, reason = "silence", speechS = turn, se = se))
    }

    /** End of stream: run any decision still pending as if silence followed. */
    fun flush(): List<Event> = push(FloatArray((delay + fallback + Audio.VAD_FRAME).toInt()))

    private fun fmtG(x: Double): String = BigDecimal(x.toString()).stripTrailingZeros().toPlainString()
}
