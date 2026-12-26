package com.lwwzh.ttsbench.probe

/** Messenger protocol between the main process and the :probe process. */
object ProbeWire {
    // main -> probe
    const val MSG_LOAD = 1
    const val MSG_ITEM = 2
    const val MSG_EXIT = 3

    // probe -> main
    const val MSG_LOG = 10
    const val MSG_READY = 11
    const val MSG_PROGRESS = 12
    const val MSG_RESULT = 13
    const val MSG_ERROR = 14

    object K {
        const val PACK_DIR = "packDir"
        const val PRECISION_DIR = "precisionDir"
        const val THREADS = "threads"
        const val TEXT = "text"
        const val LANGUAGE = "language"
        const val SPEAKER = "speaker"
        const val WAV_PATH = "wavPath"
        const val LOAD_MS = "loadMs"
        const val ORT_VERSION = "ortVersion"
        const val LANGUAGES = "languages"
        const val SPEAKERS = "speakers"
        const val MODES = "modes"
        const val PID = "pid"
        const val STAGE = "stage"
        const val MESSAGE = "message"
        const val FRAMES = "frames"
        const val SAMPLE_RATE = "sampleRate"
        const val FRONTEND_MS = "frontendMs"
        const val PREFILL_MS = "prefillMs"
        const val DECODE_MS = "decodeMs"
        const val VOCODER_MS = "vocoderMs"
        const val TOTAL_MS = "totalMs"
        const val FIRST_FRAME_MS = "firstFrameMs"
        const val FIRST_CHUNK_MS = "firstChunkMs"
        const val PSS_BEFORE = "pssBefore"
        const val PSS_AFTER = "pssAfter"
        const val VM_HWM = "vmHwm"
        const val VM_RSS = "vmRss"
        const val NATIVE_PEAK = "nativePeak"
        const val JAVA_PEAK = "javaPeak"
        const val CPU_PERCENT = "cpuPercent"
        const val THERMAL_BEFORE = "thermalBefore"
        const val THERMAL_AFTER = "thermalAfter"
        const val RMS = "rms"
        const val PEAK = "peak"
        const val CLIPPED = "clipped"
        const val SILENT = "silent"
        const val DURATION_S = "durationS"
        // generation params
        const val P_MAX_NEW = "pMaxNewTokens"
        const val P_DO_SAMPLE = "pDoSample"
        const val P_TOP_K = "pTopK"
        const val P_TOP_P = "pTopP"
        const val P_TEMP = "pTemp"
        const val P_REP_PEN = "pRepPen"
        const val P_SUB_DO_SAMPLE = "pSubDoSample"
        const val P_SUB_TOP_K = "pSubTopK"
        const val P_SUB_TOP_P = "pSubTopP"
        const val P_SUB_TEMP = "pSubTemp"
        const val P_SEED = "pSeed"
    }
}

/** Parsed outcome of one probe item (success). */
data class ItemOutcome(
    val frames: Int,
    val sampleRate: Int,
    val frontendMs: Long,
    val prefillMs: Long,
    val decodeMs: Long,
    val vocoderMs: Long,
    val totalMs: Long,
    val firstFrameMs: Long,
    val firstChunkMs: Long,
    val pssBeforeMb: Double,
    val pssAfterMb: Double,
    val vmHwmMb: Double,
    val vmRssMb: Double,
    val nativePeakMb: Double,
    val javaPeakMb: Double,
    val cpuPercent: Double,
    val thermalBefore: Int,
    val thermalAfter: Int,
    val rms: Double,
    val peakAbs: Double,
    val clipped: Boolean,
    val silent: Boolean,
    val durationS: Double,
)

data class LoadOutcome(
    val loadMs: Long,
    val ortVersion: String,
    val languages: List<String>,
    val speakers: List<String>,
    val modes: List<String>,
    val pid: Int,
)
