package com.lwwzh.ttsbench.probe

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.os.Process
import com.lwwzh.ttsbench.tts.GenerationParams
import java.io.File

sealed class LoadError(message: String) : Throwable(message) {
    class MessageError(val stage: String, val detailMessage: String) : LoadError("$stage: $detailMessage")
    class Died(val detail: String) : LoadError(detail)
    object Timeout : LoadError("load timeout")
}

sealed class ItemError(message: String) : Throwable(message) {
    class MessageError(val stage: String, val detailMessage: String) : ItemError("$stage: $detailMessage")
    class Died(val detail: String) : ItemError(detail)
    object Timeout : ItemError("item timeout")
}

/**
 * Main-process side of the probe protocol. One variant load at a time;
 * items are strictly sequential. Binder death = CRASH; timeout kills
 * the probe pid (same UID) and is reported as TIMEOUT.
 */
class ProbeClient(
    private val context: Context,
    private val log: (String) -> Unit,
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val clientMessenger = Messenger(Handler(Looper.getMainLooper()) { msg ->
        handleReply(msg)
        true
    })

    private var messenger: Messenger? = null
    private var binder: IBinder? = null
    private var probePid: Int = -1

    private var pendingLoad: ((Result<LoadOutcome>) -> Unit)? = null
    private var pendingItem: ((Result<ItemOutcome>) -> Unit)? = null
    private var pendingProgress: ((Int) -> Unit)? = null
    private var loadTimeout: Runnable? = null
    private var itemTimeout: Runnable? = null

    private val deathRecipient = IBinder.DeathRecipient {
        mainHandler.post {
            val loadCb = pendingLoad
            val itemCb = pendingItem
            clearPending()
            cleanupConnection()
            itemCb?.invoke(Result.failure(ItemError.Died("probe process died during item")))
            loadCb?.invoke(Result.failure(LoadError.Died("probe process died during load")))
        }
    }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            binder = service
            messenger = Messenger(service!!)
            try {
                service.linkToDeath(deathRecipient, 0)
            } catch (e: Exception) { }
            sendLoad()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            // System-driven disconnect (crash covered by death recipient too).
            val loadCb = pendingLoad
            val itemCb = pendingItem
            clearPending()
            cleanupConnection()
            itemCb?.invoke(Result.failure(ItemError.Died("probe service disconnected")))
            loadCb?.invoke(Result.failure(LoadError.Died("probe service disconnected")))
        }
    }

    // load request stashed until connected
    private var pendingLoadRequest: Bundle? = null

    fun startVariant(
        packDir: File,
        precisionDir: String,
        threads: Int,
        timeoutMs: Long = 240_000,
        cb: (Result<LoadOutcome>) -> Unit,
    ) {
        check(pendingLoad == null && pendingItem == null) { "probe busy" }
        pendingLoad = cb
        pendingLoadRequest = Bundle().apply {
            putString(ProbeWire.K.PACK_DIR, packDir.absolutePath)
            putString(ProbeWire.K.PRECISION_DIR, precisionDir)
            putInt(ProbeWire.K.THREADS, threads)
        }
        loadTimeout = Runnable {
            val c = pendingLoad
            pendingLoad = null
            killProbe()
            c?.invoke(Result.failure(LoadError.Timeout))
        }
        mainHandler.postDelayed(loadTimeout!!, timeoutMs)
        val intent = Intent(context, ProbeService::class.java)
        context.startService(intent)
        context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
    }

    private fun sendLoad() {
        val req = pendingLoadRequest ?: return
        val m = messenger ?: return
        try {
            m.send(Message.obtain(null, ProbeWire.MSG_LOAD).apply {
                replyTo = clientMessenger
                data = req
            })
        } catch (e: Exception) {
            val c = pendingLoad
            pendingLoad = null
            loadTimeout?.let { mainHandler.removeCallbacks(it) }
            c?.invoke(Result.failure(LoadError.MessageError("send", e.toString())))
        }
    }

    fun runItem(
        text: String,
        language: String,
        speaker: String?,
        params: GenerationParams,
        wavFile: File,
        timeoutMs: Long,
        onProgress: (Int) -> Unit,
        cb: (Result<ItemOutcome>) -> Unit,
    ) {
        if (pendingItem != null) {
            cb(Result.failure(ItemError.Died("probe busy: item already in flight")))
            return
        }
        val m = messenger ?: run {
            cb(Result.failure(ItemError.Died("probe not connected")))
            return
        }
        pendingItem = cb
        pendingProgress = onProgress
        itemTimeout = Runnable {
            val c = pendingItem
            pendingItem = null
            pendingProgress = null
            killProbe()
            c?.invoke(Result.failure(ItemError.Timeout))
        }
        mainHandler.postDelayed(itemTimeout!!, timeoutMs)
        val b = Bundle().apply {
            putString(ProbeWire.K.TEXT, text)
            putString(ProbeWire.K.LANGUAGE, language)
            putString(ProbeWire.K.SPEAKER, speaker)
            putString(ProbeWire.K.WAV_PATH, wavFile.absolutePath)
            putInt(ProbeWire.K.P_MAX_NEW, params.maxNewTokens)
            putBoolean(ProbeWire.K.P_DO_SAMPLE, params.doSample)
            putInt(ProbeWire.K.P_TOP_K, params.topK)
            putDouble(ProbeWire.K.P_TOP_P, params.topP)
            putDouble(ProbeWire.K.P_TEMP, params.temperature)
            putDouble(ProbeWire.K.P_REP_PEN, params.repetitionPenalty)
            putBoolean(ProbeWire.K.P_SUB_DO_SAMPLE, params.subDoSample)
            putInt(ProbeWire.K.P_SUB_TOP_K, params.subTopK)
            putDouble(ProbeWire.K.P_SUB_TOP_P, params.subTopP)
            putDouble(ProbeWire.K.P_SUB_TEMP, params.subTemperature)
            putLong(ProbeWire.K.P_SEED, params.seed)
        }
        try {
            m.send(Message.obtain(null, ProbeWire.MSG_ITEM).apply {
                replyTo = clientMessenger
                data = b
            })
        } catch (e: Exception) {
            itemTimeout?.let { mainHandler.removeCallbacks(it) }
            itemTimeout = null
            pendingItem = null
            pendingProgress = null
            cb(Result.failure(ItemError.MessageError("send", e.toString())))
        }
    }

    /** Ask probe to exit (it kills itself); fall back to kill after grace. */
    fun shutdown(cb: () -> Unit = {}) {
        val m = messenger
        if (m == null) {
            cleanupConnection()
            cb()
            return
        }
        try {
            m.send(Message.obtain(null, ProbeWire.MSG_EXIT))
        } catch (e: Exception) { }
        mainHandler.postDelayed({
            killProbe()
            cleanupConnection()
            cb()
        }, 600)
    }

    fun killProbe() {
        if (probePid > 0) {
            try {
                Process.killProcess(probePid)
            } catch (e: Exception) { }
        } else {
            // pid unknown (load never became ready): MSG_EXIT is handled on the
            // service's binder thread and kills the process immediately, plus
            // stopService tears down the (also startService'd) service.
            try {
                messenger?.send(Message.obtain(null, ProbeWire.MSG_EXIT))
            } catch (e: Exception) { }
            try {
                context.stopService(Intent(context, ProbeService::class.java))
            } catch (e: Exception) { }
        }
    }

    /** Activity teardown: ask probe to exit, drop the connection and timeouts. */
    fun release() {
        clearPending()
        try {
            messenger?.send(Message.obtain(null, ProbeWire.MSG_EXIT))
        } catch (e: Exception) { }
        cleanupConnection()
    }

    fun isConnected(): Boolean = messenger != null

    private fun handleReply(msg: Message) {
        val b = msg.data ?: Bundle()
        when (msg.what) {
            ProbeWire.MSG_LOG -> log(b.getString(ProbeWire.K.MESSAGE) ?: "")
            ProbeWire.MSG_READY -> {
                loadTimeout?.let { mainHandler.removeCallbacks(it) }
                loadTimeout = null
                val cb = pendingLoad
                pendingLoad = null
                pendingLoadRequest = null
                val outcome = LoadOutcome(
                    loadMs = b.getLong(ProbeWire.K.LOAD_MS),
                    ortVersion = b.getString(ProbeWire.K.ORT_VERSION) ?: "unknown",
                    languages = splitOrEmpty(b.getString(ProbeWire.K.LANGUAGES)),
                    speakers = splitOrEmpty(b.getString(ProbeWire.K.SPEAKERS)),
                    modes = splitOrEmpty(b.getString(ProbeWire.K.MODES)),
                    pid = b.getInt(ProbeWire.K.PID),
                )
                probePid = outcome.pid
                cb?.invoke(Result.success(outcome))
            }
            ProbeWire.MSG_PROGRESS -> pendingProgress?.invoke(b.getInt(ProbeWire.K.FRAMES))
            ProbeWire.MSG_RESULT -> {
                itemTimeout?.let { mainHandler.removeCallbacks(it) }
                itemTimeout = null
                val cb = pendingItem
                pendingItem = null
                pendingProgress = null
                cb?.invoke(Result.success(parseItemOutcome(b)))
            }
            ProbeWire.MSG_ERROR -> {
                val stage = b.getString(ProbeWire.K.STAGE) ?: ""
                val message = b.getString(ProbeWire.K.MESSAGE) ?: ""
                val loadCb = pendingLoad
                val itemCb = pendingItem
                clearPending()
                if (loadCb != null) {
                    loadCb(Result.failure(LoadError.MessageError(stage, message)))
                } else {
                    itemCb?.invoke(Result.failure(ItemError.MessageError(stage, message)))
                }
            }
        }
    }

    private fun parseItemOutcome(b: Bundle): ItemOutcome = ItemOutcome(
        frames = b.getInt(ProbeWire.K.FRAMES),
        sampleRate = b.getInt(ProbeWire.K.SAMPLE_RATE),
        frontendMs = b.getLong(ProbeWire.K.FRONTEND_MS),
        prefillMs = b.getLong(ProbeWire.K.PREFILL_MS),
        decodeMs = b.getLong(ProbeWire.K.DECODE_MS),
        vocoderMs = b.getLong(ProbeWire.K.VOCODER_MS),
        totalMs = b.getLong(ProbeWire.K.TOTAL_MS),
        firstFrameMs = b.getLong(ProbeWire.K.FIRST_FRAME_MS, -1),
        firstChunkMs = b.getLong(ProbeWire.K.FIRST_CHUNK_MS, -1),
        pssBeforeMb = b.getDouble(ProbeWire.K.PSS_BEFORE, -1.0),
        pssAfterMb = b.getDouble(ProbeWire.K.PSS_AFTER, -1.0),
        vmHwmMb = b.getDouble(ProbeWire.K.VM_HWM, -1.0),
        vmRssMb = b.getDouble(ProbeWire.K.VM_RSS, -1.0),
        nativePeakMb = b.getDouble(ProbeWire.K.NATIVE_PEAK, -1.0),
        javaPeakMb = b.getDouble(ProbeWire.K.JAVA_PEAK, -1.0),
        cpuPercent = b.getDouble(ProbeWire.K.CPU_PERCENT, -1.0),
        thermalBefore = b.getInt(ProbeWire.K.THERMAL_BEFORE, -1),
        thermalAfter = b.getInt(ProbeWire.K.THERMAL_AFTER, -1),
        rms = b.getDouble(ProbeWire.K.RMS, -1.0),
        peakAbs = b.getDouble(ProbeWire.K.PEAK, -1.0),
        clipped = b.getBoolean(ProbeWire.K.CLIPPED),
        silent = b.getBoolean(ProbeWire.K.SILENT),
        durationS = b.getDouble(ProbeWire.K.DURATION_S, 0.0),
    )

    private fun splitOrEmpty(s: String?): List<String> =
        if (s.isNullOrEmpty()) emptyList() else s.split(",").filter { it.isNotEmpty() }

    private fun clearPending() {
        pendingLoad = null
        pendingItem = null
        pendingProgress = null
        pendingLoadRequest = null
        loadTimeout?.let { mainHandler.removeCallbacks(it) }
        itemTimeout?.let { mainHandler.removeCallbacks(it) }
        loadTimeout = null
        itemTimeout = null
    }

    private fun cleanupConnection() {
        try {
            binder?.unlinkToDeath(deathRecipient, 0)
        } catch (e: Exception) { }
        try {
            context.unbindService(connection)
        } catch (e: Exception) { }
        messenger = null
        binder = null
        probePid = -1
    }
}


