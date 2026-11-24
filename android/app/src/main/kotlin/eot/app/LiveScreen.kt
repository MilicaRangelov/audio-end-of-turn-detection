package eot.app

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import eot.core.Manifest
import java.util.Locale

private val GREEN = Color(0xFF2E9E5B)
private val GREY = Color(0xFF8A8F98)
private val ORANGE = Color(0xFFE08A1E)
private val BLUE = Color(0xFF3D7BD9)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LiveScreen(
    manifest: Manifest,
    settings: LiveSettings,
    running: Boolean,
    state: LiveState,
    pauseS: Double,
    message: String,
    decisions: List<Decision>,
    canShare: Boolean,
    onSettings: (LiveSettings) -> Unit,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onWrong: () -> Unit,
    onShare: () -> Unit,
    modifier: Modifier = Modifier,
) {
    fun thr(key: String) = settings.thresholds[key] ?: manifest.model(key).threshold

    Column(modifier.fillMaxSize().padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        StatusOrb(state, pauseS, running, message)

        // who decides
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            Mode.entries.forEachIndexed { i, m ->
                SegmentedButton(selected = settings.mode == m, onClick = { onSettings(settings.copy(mode = m)) },
                                shape = SegmentedButtonDefaults.itemShape(i, Mode.entries.size)) {
                    Text(m.label, fontSize = 13.sp, maxLines = 1)
                }
            }
        }

        // two sliders, fixed height in every mode (the screen must not jump)
        Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)) {
            Column(Modifier.padding(horizontal = 14.dp, vertical = 4.dp)) {
                val key = settings.mode.key
                if (key != null) {
                    SliderRow("Threshold", String.format(Locale.US, "%.2f", thr(key)), thr(key).toFloat(), 0.05f..0.99f) {
                        onSettings(settings.copy(thresholds = settings.thresholds + (key to round2(it))))
                    }
                    SliderRow("Fallback", String.format(Locale.US, "%.1f s", settings.fallbackS),
                              settings.fallbackS.toFloat(), 0.4f..3.0f) {
                        onSettings(settings.copy(fallbackS = Math.round(it * 10) / 10.0))
                    }
                } else {
                    SliderRow("Silence", String.format(Locale.US, "%.1f s", settings.silenceS),
                              settings.silenceS.toFloat(), 0.3f..1.5f) {
                        onSettings(settings.copy(silenceS = Math.round(it * 10) / 10.0))
                    }
                    Text("The classic bot: answers after this much silence. No model.",
                         style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                         modifier = Modifier.height(32.dp).padding(top = 6.dp))
                }
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            if (!running) Button(onClick = onStart, modifier = Modifier.weight(1f).height(52.dp)) { Text("Start", fontSize = 16.sp) }
            else Button(onClick = onStop, modifier = Modifier.weight(1f).height(52.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)) {
                Text("Stop", fontSize = 16.sp)
            }
            OutlinedButton(enabled = running, onClick = onWrong, modifier = Modifier.height(52.dp)) { Text("Wrong") }
            OutlinedButton(enabled = canShare && !running, onClick = onShare, modifier = Modifier.height(52.dp)) { Text("Share") }
        }

        // decisions, oldest at the top, newest at the bottom (like a chat), auto-scrolling
        val shown = decisions.filter { it.kind.isNotEmpty() }
        val list = rememberLazyListState()
        LaunchedEffect(shown.size) { if (shown.isNotEmpty()) list.animateScrollToItem(shown.size - 1) }
        LazyColumn(state = list, verticalArrangement = Arrangement.spacedBy(6.dp),
                   modifier = Modifier.fillMaxWidth().weight(1f)) {
            items(shown, key = { it.speechEnd }) { DecisionRow(it, manifest, settings) }
            item { Spacer(Modifier.height(8.dp)) }
        }
    }
}

@Composable
private fun StatusOrb(state: LiveState, pauseS: Double, running: Boolean, message: String) {
    val (label, color) = when (state) {
        LiveState.IDLE -> "Press Start and talk to the bot" to GREY
        LiveState.PREPARING -> "Preparing ..." to GREY
        LiveState.LISTENING -> "Listening" to BLUE
        LiveState.USER -> "You are speaking" to GREEN
        LiveState.PAUSE -> String.format(Locale.US, "Pause  %.1f s", pauseS) to ORANGE
        LiveState.BOT -> "Bot is speaking" to Color(0xFF7B61C9)
    }
    val c by animateColorAsState(color, label = "orb")
    val grow by animateFloatAsState(if (state == LiveState.USER || state == LiveState.BOT) 1.15f else 1f, label = "grow")
    Row(Modifier.fillMaxWidth().height(88.dp).padding(top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(56.dp), contentAlignment = Alignment.Center) {
            Box(Modifier.size(44.dp).scale(grow).background(c, CircleShape))
        }
        Spacer(Modifier.width(16.dp))
        Column {
            Text(label, style = MaterialTheme.typography.titleLarge, maxLines = 1)
            Text(message.ifEmpty { if (running) "Phone microphone with echo cancellation" else " " },
                 style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                 maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
    }
}

/** Compact slider: small round thumb, thin track, one 32 dp row. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SliderRow(name: String, value: String, v: Float, range: ClosedFloatingPointRange<Float>, onChange: (Float) -> Unit) {
    val interaction = remember { MutableInteractionSource() }
    val primary = MaterialTheme.colorScheme.primary
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.height(32.dp)) {
        Text(name, modifier = Modifier.width(68.dp), style = MaterialTheme.typography.bodySmall)
        Slider(value = v, onValueChange = onChange, valueRange = range, interactionSource = interaction,
               modifier = Modifier.weight(1f).height(24.dp),
               thumb = { Box(Modifier.size(14.dp).background(primary, CircleShape)) },
               track = { st -> SliderDefaults.Track(sliderState = st, modifier = Modifier.height(4.dp),
                                                    thumbTrackGapSize = 0.dp, drawStopIndicator = null) })
        Text(value, modifier = Modifier.width(52.dp).padding(start = 8.dp), style = MaterialTheme.typography.bodySmall,
             fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun DecisionRow(d: Decision, manifest: Manifest, settings: LiveSettings) {
    val (label, color) = when (d.kind) {
        "end_of_turn" -> "ANSWER" to GREEN
        "hold" -> "WAIT" to GREY
        "barge_in" -> "BOT STOPS" to ORANGE
        else -> "IGNORED" to BLUE // backchannel while the bot talks
    }
    val wait = if (d.kind == "end_of_turn" && d.reason == "fallback") "after waiting" else "after"
    Row(Modifier.fillMaxWidth().height(64.dp)
            .background(if (d.wrong) Color(0x33E53935) else MaterialTheme.colorScheme.surfaceContainerLow, RoundedCornerShape(14.dp))
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 12.sp, maxLines = 1,
             modifier = Modifier.width(84.dp).background(color, RoundedCornerShape(8.dp)).padding(vertical = 4.dp, horizontal = 6.dp))
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(String.format(Locale.US, "%s %.2f s", wait, d.afterS) + if (d.wrong) "  ·  marked wrong" else "",
                 style = MaterialTheme.typography.bodyMedium, maxLines = 1)
            // the other models, same moment (speech end + 0.2 s); always one line, so rows never change height
            val others = d.others.entries.sortedBy { listOf("pauc", "base", "smart-turn").indexOf(it.key) }
                .joinToString("   ") { (k, p) -> String.format(Locale.US, "%s %.2f", short(k), p) }
            Text(others.ifEmpty { " " }, style = MaterialTheme.typography.bodySmall,
                 color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        Column(horizontalAlignment = Alignment.End, modifier = Modifier.width(64.dp)) {
            Text(d.p?.let { String.format(Locale.US, "%.2f", it) } ?: "–", fontSize = 22.sp, fontWeight = FontWeight.SemiBold)
            Text(d.mode.label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                 maxLines = 1)
        }
    }
}

private fun short(key: String) = when (key) { "pauc" -> "Tiny"; "base" -> "Base"; else -> "smart-turn" }
private fun round2(x: Float) = Math.round(x * 100) / 100.0
