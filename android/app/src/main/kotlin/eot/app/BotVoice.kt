package eot.app

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import eot.core.Wav
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/** Canned replies, as scripts/turn_bot.py (the bot does not understand, it only takes turns). */
object Replies {
    val SHORT = mapOf(
        "en" to listOf("Okay.", "I see.", "Mm-hm, go on.", "Right.", "Got it."),
        "sr" to listOf("Dobro.", "Razumem.", "Aha, nastavi.", "Tako je.", "Jasno."),
    )
    val LONG = mapOf(
        "en" to listOf(
            "That's interesting. Could you tell me a little more about it, and maybe give me an example of what you mean?",
            "Alright. Let me repeat that back to make sure I understood everything, and then we can move on to the next question.",
            "Thanks for explaining. I think I follow, but I would like to hear how that worked out in the end, if you remember.",
            "Okay, so if I understood you correctly, there are a few different parts to this, and we should probably go through them one by one.",
        ),
        "sr" to listOf(
            "To je zanimljivo. Možeš li da mi kažeš nešto više o tome, i možda da navedeš primer na šta tačno misliš?",
            "Dobro. Da ponovim ukratko, da proverim da li sam sve dobro razumeo, pa možemo da pređemo na sledeće pitanje.",
            "Hvala na objašnjenju. Mislim da te pratim, ali bih voleo da čujem kako se to na kraju završilo, ako se sećaš.",
            "U redu, ako sam te dobro razumeo, tu ima nekoliko različitih delova, i verovatno bi trebalo da ih prođemo jedan po jedan.",
        ),
    )
}

/** One synthesised reply: audio at the engine's rate for playback, and at 16 kHz for bot.wav. */
class Reply(val text: String, val long: Boolean, val pcm: FloatArray, val rate: Int, val pcm16k: FloatArray) {
    val seconds: Double get() = pcm.size.toDouble() / rate
}

/**
 * The phone's own TextToSpeech (Samsung / Google voices are neural), synthesised once
 * to WAV files and cached, then played with an AudioTrack. Owning the playback means
 * the bot knows exactly when it is talking (for barge-in) and what it said (bot.wav).
 * A neural voice that ships with the app (Piper via sherpa-onnx) is step M7.
 */
object BotVoice {
    /** Synthesises all replies for [language] ("en" / "sr"). Blocking - call off the main thread. */
    fun prepare(context: Context, language: String, log: (String) -> Unit): List<Reply> {
        val dir = File(context.cacheDir, "tts").apply { mkdirs() }
        val locale = if (language == "sr") Locale.forLanguageTag("sr-Latn-RS") else Locale.US
        val ready = CountDownLatch(1)
        var status = TextToSpeech.ERROR
        val tts = TextToSpeech(context.applicationContext) { status = it; ready.countDown() }
        try {
            check(ready.await(15, TimeUnit.SECONDS) && status == TextToSpeech.SUCCESS) { "TextToSpeech did not start" }
            var lang = tts.setLanguage(locale)
            if (lang < 0 && language == "sr") lang = tts.setLanguage(Locale.forLanguageTag("sr"))
            check(lang >= 0) {
                "No ${locale.displayLanguage} voice on this phone (code $lang). Install it in Settings -> " +
                    "General management -> Text-to-speech, or pick English."
            }
            val voiceName = tts.voice?.name ?: "default"
            log("Voice: $voiceName (${tts.defaultEngine})")

            val pending = java.util.concurrent.ConcurrentHashMap<String, CountDownLatch>()
            tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(id: String) {}
                override fun onDone(id: String) { pending[id]?.countDown() }
                @Deprecated("old API") override fun onError(id: String) { pending[id]?.countDown() }
                override fun onError(id: String, errorCode: Int) { pending[id]?.countDown() }
            })
            val texts = Replies.SHORT.getValue(language).map { it to false } + Replies.LONG.getValue(language).map { it to true }
            return texts.map { (text, long) ->
                val file = File(dir, hash("$voiceName|$text") + ".wav")
                if (!file.exists() || file.length() < 1000) {
                    val latch = CountDownLatch(1)
                    val id = file.name
                    pending[id] = latch
                    val tmp = File(dir, "$id.tmp")
                    check(tts.synthesizeToFile(text, Bundle(), tmp, id) == TextToSpeech.SUCCESS) { "TTS failed: $text" }
                    check(latch.await(30, TimeUnit.SECONDS)) { "TTS timed out: $text" }
                    tmp.renameTo(file)
                }
                val (pcm, rate) = Wav.readAny(file.readBytes())
                val trimmed = trim(pcm, rate)
                Reply(text, long, trimmed, rate, Wav.resample(trimmed, rate))
            }
        } finally {
            tts.shutdown()
        }
    }

    /** Cut lead-in / trailing silence (turn_bot.trim), or the bot "talks" while silent. */
    private fun trim(a: FloatArray, rate: Int, level: Float = 0.005f, padS: Double = 0.03): FloatArray {
        val first = a.indexOfFirst { abs(it) > level }
        if (first < 0) return a
        val last = a.indexOfLast { abs(it) > level }
        val pad = (padS * rate).toInt()
        return a.copyOfRange(maxOf(0, first - pad), minOf(a.size, last + pad))
    }

    private fun hash(s: String) = MessageDigest.getInstance("MD5").digest(s.toByteArray())
        .joinToString("") { "%02x".format(it) }.take(12)
}

/** Plays one reply at a time; [playing] is true until it ends or is stopped (barge-in). */
class BotPlayer(private val communication: Boolean) {
    var playing = false
        private set
    var current: Reply? = null
        private set
    private var track: AudioTrack? = null
    private var until = 0L

    fun say(r: Reply) {
        stop()
        val attrs = AudioAttributes.Builder()
            .setUsage(if (communication) AudioAttributes.USAGE_VOICE_COMMUNICATION else AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()
        val fmt = AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(r.rate)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()
        val t = AudioTrack.Builder().setAudioAttributes(attrs).setAudioFormat(fmt)
            .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(r.pcm.size * 4).build()
        t.write(r.pcm, 0, r.pcm.size, AudioTrack.WRITE_BLOCKING)
        t.play()
        track = t
        current = r
        playing = true
        until = System.nanoTime() + (r.seconds * 1e9).toLong()
    }

    /** True once, when the reply has just finished by itself. */
    fun tick(): Boolean {
        if (playing && System.nanoTime() >= until) {
            release()
            return true
        }
        return false
    }

    fun stop() {
        if (track != null) release()
    }

    private fun release() {
        track?.let { runCatching { it.pause(); it.flush(); it.stop() }; it.release() }
        track = null
        playing = false
    }
}
