package com.lwwzh.ttsbench.probe

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.PowerManager
import android.os.Process
import com.lwwzh.ttsbench.bench.AndroidMemSampler
import com.lwwzh.ttsbench.bench.AudioCheck
import com.lwwzh.ttsbench.bench.ProcStatus
import com.lwwzh.ttsbench.bench.WavIo
import com.lwwzh.ttsbench.tts.GenerationParams
import com.lwwzh.ttsbench.tts.Qwen3Adapter
import com.lwwzh.ttsbench.tts.SynthRequest
import com.lwwzh.ttsbench.tts.TtsBackend
import org.json.JSONObject
import java.io.File

/**
 * Benchmark worker running in the :probe process (perftest pattern):
 * fresh VmHWM baseline per fresh process, crash isolation via binder death.
 * One adapter load per process; items run sequentially on one thread.
 */
class ProbeService : Service() {
    private var workerThread: HandlerThread? = null
    private var handler: Handler? = null
    // Binder threads land here; forward serially onto the worker thread.
    // MSG_EXIT is handled HERE (not queued behind a possibly hung load/item
    // on the worker thread) so a stuck probe can always be killed.
    private val messenger = Messenger(Handler { msg ->
        when (msg.what) {
            ProbeWire.MSG_EXIT -> Process.killProcess(Process.myPid())
            ProbeWire.MSG_LOAD, ProbeWire.MSG_ITEM -> {
                ensureWorker()
                handler?.sendMessage(Message.obtain(msg))
            }
            else -> { /* unexpected inbound what; ignore */ }
        }
        true
    })

    private fun ensureWorker() {
        if (handler != null) return
        workerThread = HandlerThread("probe-worker").apply { start() }
        handler = Handler(workerThread!!.looper) { msg ->
            try {
                doHandle(msg)
            } catch (t: Throwable) {
                try {
                    replyError(msg.replyTo, "dispatch", t)
                } catch (e: Exception) { }
            }
            true
        }
    }

    private var backend: TtsBackend? = null
    private val sampler = AndroidMemSampler()
    private var samplerStarted = false

    override fun onCreate() {
        super.onCreate()
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "TTS benchmark probe", NotificationManager.IMPORTANCE_LOW)
        )
        val notif = Notification.Builder(this, CHANNEL)
            .setContentTitle("TTS Bench probe")
            .setContentText("Running on-device TTS benchmark…")
            .setSmallIcon(android.R.drawable.ic_menu_info_details)
            .build()
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(1, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(1, notif)
        }
        ensureWorker()
    }

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        try { backend?.close() } catch (e: Exception) { }
        sampler.stop()
        workerThread?.quitSafely()
        super.onDestroy()
    }

    private fun doHandle(msg: Message) {
        when (msg.what) {
            ProbeWire.MSG_LOAD -> handleLoad(msg)
            ProbeWire.MSG_ITEM -> handleItem(msg)
            ProbeWire.MSG_EXIT -> {
                val pid = Process.myPid()
                handler?.postDelayed({ Process.killProcess(pid) }, 150)
            }
        }
    }

    private fun handleLoad(msg: Message) {
        val replyTo = msg.replyTo
        val b = msg.data
        try {
            val packDir = File(b.getString(ProbeWire.K.PACK_DIR)!!)
            val precisionDir = b.getString(ProbeWire.K.PRECISION_DIR) ?: ""
            val threads = b.getInt(ProbeWire.K.THREADS, 4)
            val manifest = JSONObject(File(packDir, "manifest.json").readText())
            val type = manifest.getString("type")
            if (!samplerStarted) {
                sampler.start()
                samplerStarted = true
            }
            backend?.close()
            backend = null
            val adapter: TtsBackend = when (type) {
                Qwen3Adapter.TYPE -> Qwen3Adapter()
                else -> throw IllegalArgumentException("unsupported pack type: $type")
            }
            val result = try {
                adapter.load(packDir, precisionDir, threads) { line ->
                    sendLog(replyTo, line)
                }
            } catch (t: Throwable) {
                try { adapter.close() } catch (e: Exception) { }
                throw t
            }
            // Publish only after a fully successful load.
            backend = adapter
            val caps = adapter.capabilities(packDir)
            val out = Bundle().apply {
                putLong(ProbeWire.K.LOAD_MS, result.loadMs)
                putString(ProbeWire.K.ORT_VERSION, result.ortVersion)
                putString(ProbeWire.K.LANGUAGES, caps.languages.joinToString(","))
                putString(ProbeWire.K.SPEAKERS, caps.speakers.joinToString(","))
                putString(ProbeWire.K.MODES, caps.modes.joinToString(","))
                putInt(ProbeWire.K.PID, Process.myPid())
            }
            replyTo?.send(Message.obtain(null, ProbeWire.MSG_READY).apply { data = out })
        } catch (t: Throwable) {
            replyError(replyTo, "load", t)
        }
    }

    private fun handleItem(msg: Message) {
        val replyTo = msg.replyTo
        val b = msg.data
        val adapter = backend
        if (adapter == null) {
            replyError(replyTo, "item", IllegalStateException("backend not loaded"))
            return
        }
        try {
            val d = GenerationParams() // single source of defaults
            val params = GenerationParams(
                maxNewTokens = b.getInt(ProbeWire.K.P_MAX_NEW, d.maxNewTokens),
                doSample = b.getBoolean(ProbeWire.K.P_DO_SAMPLE, d.doSample),
                topK = b.getInt(ProbeWire.K.P_TOP_K, d.topK),
                topP = b.getDouble(ProbeWire.K.P_TOP_P, d.topP),
                temperature = b.getDouble(ProbeWire.K.P_TEMP, d.temperature),
                repetitionPenalty = b.getDouble(ProbeWire.K.P_REP_PEN, d.repetitionPenalty),
                subDoSample = b.getBoolean(ProbeWire.K.P_SUB_DO_SAMPLE, d.subDoSample),
                subTopK = b.getInt(ProbeWire.K.P_SUB_TOP_K, d.subTopK),
                subTopP = b.getDouble(ProbeWire.K.P_SUB_TOP_P, d.subTopP),
                subTemperature = b.getDouble(ProbeWire.K.P_SUB_TEMP, d.subTemperature),
                seed = b.getLong(ProbeWire.K.P_SEED, d.seed),
            )
            val request = SynthRequest(
                text = b.getString(ProbeWire.K.TEXT) ?: "",
                language = b.getString(ProbeWire.K.LANGUAGE) ?: "Auto",
                speaker = b.getString(ProbeWire.K.SPEAKER),
                params = params,
            )
            val wallStartMs = System.currentTimeMillis()
            val elapsedCpuStart = try { Process.getElapsedCpuTime() } catch (e: Exception) { -1L }
            val pssBefore = AndroidMemSampler.pssMb(this)
            val thermalBefore = thermalStatus()
            sampler.aggregator.reset()

            var lastProgress = 0
            val result = adapter.synthesize(request, onChunk = {}, onProgress = { frames ->
                if (frames - lastProgress >= 25) {
                    lastProgress = frames
                    try {
                        replyTo?.send(Message.obtain(null, ProbeWire.MSG_PROGRESS).apply {
                            data = Bundle().apply { putInt(ProbeWire.K.FRAMES, frames) }
                        })
                    } catch (e: Exception) { }
                }
            })

            val wavPath = b.getString(ProbeWire.K.WAV_PATH)!!
            WavIo.writePcm16(File(wavPath), result.samples, result.sampleRate)
            val wallMs = System.currentTimeMillis() - wallStartMs
            val elapsedCpuEnd = try { Process.getElapsedCpuTime() } catch (e: Exception) { -1L }
            val cpuPercent = if (elapsedCpuStart >= 0 && elapsedCpuEnd >= elapsedCpuStart && wallMs > 0) {
                (elapsedCpuEnd - elapsedCpuStart).toDouble() / wallMs * 100.0
            } else -1.0
            val statusText = ProcStatus.readSelfStatus()
            val out = Bundle().apply {
                val t = result.timings
                putInt(ProbeWire.K.FRAMES, result.frames)
                putInt(ProbeWire.K.SAMPLE_RATE, result.sampleRate)
                putLong(ProbeWire.K.FRONTEND_MS, t.frontendMs)
                putLong(ProbeWire.K.PREFILL_MS, t.prefillMs)
                putLong(ProbeWire.K.DECODE_MS, t.decodeMs)
                putLong(ProbeWire.K.VOCODER_MS, t.vocoderMs)
                putLong(ProbeWire.K.TOTAL_MS, t.totalMs)
                putLong(ProbeWire.K.FIRST_FRAME_MS, t.firstFrameMs ?: -1L)
                putLong(ProbeWire.K.FIRST_CHUNK_MS, t.firstChunkMs ?: -1L)
                putDouble(ProbeWire.K.PSS_BEFORE, pssBefore)
                putDouble(ProbeWire.K.PSS_AFTER, AndroidMemSampler.pssMb(this@ProbeService))
                putDouble(ProbeWire.K.VM_HWM, ProcStatus.vmHwmMb(statusText))
                putDouble(ProbeWire.K.VM_RSS, ProcStatus.vmRssMb(statusText))
                putDouble(ProbeWire.K.NATIVE_PEAK, sampler.aggregator.nativePeakMb())
                putDouble(ProbeWire.K.JAVA_PEAK, sampler.aggregator.javaPeakMb())
                putDouble(ProbeWire.K.CPU_PERCENT, cpuPercent)
                putInt(ProbeWire.K.THERMAL_BEFORE, thermalBefore)
                putInt(ProbeWire.K.THERMAL_AFTER, thermalStatus())
                putDouble(ProbeWire.K.RMS, AudioCheck.rms(result.samples))
                putDouble(ProbeWire.K.PEAK, AudioCheck.peakAbs(result.samples).toDouble())
                putBoolean(ProbeWire.K.CLIPPED, AudioCheck.isClipped(result.samples))
                putBoolean(ProbeWire.K.SILENT, AudioCheck.isSilent(result.samples))
                putDouble(
                    ProbeWire.K.DURATION_S,
                    if (result.sampleRate > 0) result.samples.size.toDouble() / result.sampleRate else 0.0,
                )
            }
            replyTo?.send(Message.obtain(null, ProbeWire.MSG_RESULT).apply { data = out })
        } catch (t: Throwable) {
            replyError(replyTo, "item", t)
        }
    }

    private fun thermalStatus(): Int = try {
        if (Build.VERSION.SDK_INT >= 29) {
            val pm = getSystemService(PowerManager::class.java)
            pm?.currentThermalStatus ?: -1
        } else {
            -1
        }
    } catch (e: Exception) {
        -1
    }

    private fun sendLog(replyTo: Messenger?, line: String) {
        try {
            replyTo?.send(Message.obtain(null, ProbeWire.MSG_LOG).apply {
                data = Bundle().apply { putString(ProbeWire.K.MESSAGE, line) }
            })
        } catch (e: Exception) { }
    }

    private fun replyError(replyTo: Messenger?, stage: String, t: Throwable) {
        val trace = try {
            android.util.Log.getStackTraceString(t)
        } catch (e: Exception) {
            t.toString()
        }
        try {
            replyTo?.send(Message.obtain(null, ProbeWire.MSG_ERROR).apply {
                data = Bundle().apply {
                    putString(ProbeWire.K.STAGE, stage)
                    putString(ProbeWire.K.MESSAGE, trace.take(4000))
                }
            })
        } catch (e: Exception) { }
    }

    companion object {
        private const val CHANNEL = "ttsbench-probe"
    }
}
