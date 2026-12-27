package com.lwwzh.ttsbench.bench

import com.lwwzh.ttsbench.tts.GenerationParams
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

/** Device fingerprint recorded with every suite (schema v2). */
data class DeviceInfo(
    val manufacturer: String,
    val model: String,
    val soc: String,
    val cpus: Int,
    val totalRamMb: Long,
    val androidRelease: String,
    val sdkInt: Int,
    val abis: List<String>,
    val ortVersion: String,
    val device: String = "",
    val hardware: String = "",
    val app: String = "ttsbench",
) {
    /** Coarse RAM-based device tier label (inferred; raw RAM is also recorded). */
    val deviceTier: String
        get() = when {
            totalRamMb >= 12 * 1024 -> "flagship-tier"
            totalRamMb >= 8 * 1024 -> "high-tier"
            totalRamMb >= 6 * 1024 -> "mid-tier"
            totalRamMb > 0 -> "entry-tier"
            else -> "unknown"
        }
}

data class RunMemory(
    var pssBeforeMb: Double = -1.0,
    var pssAfterMb: Double = -1.0,
    var vmHwmMb: Double = -1.0,
    var vmRssMb: Double = -1.0,
    var nativePeakMb: Double = -1.0,
    var javaPeakMb: Double = -1.0,
) {
    val pssDeltaMb: Double
        get() = if (pssBeforeMb >= 0 && pssAfterMb >= 0) pssAfterMb - pssBeforeMb else -1.0

    fun toJson(): JSONObject = JSONObject()
        .put("pssBeforeMb", pssBeforeMb)
        .put("pssAfterMb", pssAfterMb)
        .put("pssDeltaMb", pssDeltaMb)
        .put("vmHwmMb", vmHwmMb)
        .put("vmRssMb", vmRssMb)
        .put("nativePeakMb", nativePeakMb)
        .put("javaPeakMb", javaPeakMb)
}

data class RunTimings(
    var loadMs: Long = -1,
    var frontendMs: Long = -1,
    var prefillMs: Long = -1,
    var decodeMs: Long = -1,
    var vocoderMs: Long = -1,
    var totalSynthMs: Long = -1,
    var firstFrameMs: Long = -1,
    var firstChunkMs: Long = -1,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("loadMs", loadMs)
        .put("frontendMs", frontendMs)
        .put("prefillMs", prefillMs)
        .put("decodeMs", decodeMs)
        .put("vocoderMs", vocoderMs)
        .put("totalSynthMs", totalSynthMs)
        .put("firstFrameMs", firstFrameMs)
        .put("firstChunkMs", firstChunkMs)
}

/** Per-item outcome states (perftest semantics). */
enum class RunStatus { OK, FAIL, CRASH, TIMEOUT, SILENT }

/**
 * Device-state snapshot (MicMask TtsBench `state()` shape): thermal status +
 * headroom and battery level/temperature/plugged, captured before/after runs
 * and at suite start/end.
 */
data class DeviceStateSnapshot(
    val thermal: Int = -1,
    val thermalHeadroom: Double = -1.0,
    val batteryPercent: Int = -1,
    val batteryTempC: Double = -1.0,
    val plugged: Boolean = false,
    val timeMs: Long = 0,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("thermal", thermal)
        .put("thermalHeadroom", thermalHeadroom)
        .put("batteryPercent", batteryPercent)
        .put("batteryTempC", batteryTempC)
        .put("plugged", plugged)
        .put("timeMs", timeMs)
}

/**
 * One run. QUICK warmups never reach the report; FULL warmups are recorded
 * with [warmup]=true (raw `variants[]` runs include them) but every median
 * aggregates measured runs only.
 */
data class RunRecord(
    val packName: String,
    val packType: String,
    val precisionDir: String,
    val corpusId: String,
    val text: String,
    val language: String,
    val speaker: String?,
    val threads: Int,
    val repeatIndex: Int,
    val warmup: Boolean = false,
    val params: GenerationParams,
    val mode: String = "unknown",
    var status: RunStatus = RunStatus.OK,
    var error: String? = null,
    var timings: RunTimings = RunTimings(),
    var frames: Int = 0,
    var audioDurationS: Double = 0.0,
    var sampleRate: Int = 24000,
    var memory: RunMemory = RunMemory(),
    var cpuPercent: Double = -1.0,
    var thermalBefore: Int = -1,
    var thermalAfter: Int = -1,
    var thermalHeadroomBefore: Double = -1.0,
    var thermalHeadroomAfter: Double = -1.0,
    var batteryBeforePct: Int = -1,
    var batteryAfterPct: Int = -1,
    var batteryTempBeforeC: Double = -1.0,
    var batteryTempAfterC: Double = -1.0,
    var pluggedBefore: Boolean = false,
    var pluggedAfter: Boolean = false,
    /** Set by ReportWriter: the OK measured run whose synth time is the case median. */
    var isMedianRun: Boolean = false,
    var rms: Double = -1.0,
    var peakAbs: Double = -1.0,
    var clipped: Boolean = false,
    var wavFile: String? = null,
) {
    val rtf: Double
        get() = if (audioDurationS > 0 && timings.totalSynthMs > 0) {
            (timings.totalSynthMs / 1000.0) / audioDurationS
        } else -1.0

    /**
     * Time to first playable audio, MicMask TtsBench fallback chain: first
     * vocoder chunk -> first frame -> whole synthesis. -1 when nothing ran.
     */
    val ttfaMs: Long
        get() = when {
            timings.firstChunkMs > 0 -> timings.firstChunkMs
            timings.firstFrameMs > 0 -> timings.firstFrameMs
            timings.totalSynthMs > 0 -> timings.totalSynthMs
            else -> -1L
        }

    /** Decode (AR-stage) wall time per generated frame; -1 when unavailable. */
    val msPerFrame: Double
        get() = if (frames > 0 && timings.decodeMs >= 0) timings.decodeMs.toDouble() / frames else -1.0

    val isInt4: Boolean get() = precisionDir.contains("int4", ignoreCase = true)

    fun toJson(): JSONObject = JSONObject()
        .put("packName", packName)
        .put("packType", packType)
        .put("precisionDir", precisionDir)
        .put("corpusId", corpusId)
        .put("text", text)
        .put("textChars", text.length)
        .put("language", language)
        .put("speaker", speaker ?: JSONObject.NULL)
        .put("mode", mode)
        .put("threads", threads)
        .put("repeatIndex", repeatIndex)
        .put("warmup", warmup)
        .put("isMedianRun", isMedianRun)
        .put("params", params.toJson())
        .put("status", status.name)
        .put("error", error ?: JSONObject.NULL)
        .put("timings", timings.toJson())
        .put("frames", frames)
        .put("audioDurationS", audioDurationS)
        .put("sampleRate", sampleRate)
        .put("rtf", rtf)
        .put("ttfaMs", ttfaMs)
        .put("msPerFrame", msPerFrame)
        .put("memory", memory.toJson())
        .put("cpuPercent", cpuPercent)
        .put("thermalBefore", thermalBefore)
        .put("thermalAfter", thermalAfter)
        .put("thermalHeadroomBefore", thermalHeadroomBefore)
        .put("thermalHeadroomAfter", thermalHeadroomAfter)
        .put("batteryBeforePct", batteryBeforePct)
        .put("batteryAfterPct", batteryAfterPct)
        .put("batteryTempBeforeC", batteryTempBeforeC)
        .put("batteryTempAfterC", batteryTempAfterC)
        .put("pluggedBefore", pluggedBefore)
        .put("pluggedAfter", pluggedAfter)
        .put("rms", rms)
        .put("peakAbs", peakAbs)
        .put("clipped", clipped)
        .put("wavFile", wavFile ?: JSONObject.NULL)
}

/** Suite-level header: packs involved + suite kind. */
data class SuiteHeader(
    val suiteKind: String,
    val startedAtIso: String,
    val packs: List<PackInfo>,
    val executionProvider: String = "CPU",
    val notes: List<String> = emptyList(),
    val finishedAtIso: String? = null,
    val stateStart: DeviceStateSnapshot? = null,
    val stateEnd: DeviceStateSnapshot? = null,
)

object ReportWriter {
    const val SCHEMA_VERSION = 2

    fun median(values: List<Double>): Double {
        if (values.isEmpty()) return -1.0
        val s = values.sorted()
        val mid = s.size / 2
        return if (s.size % 2 == 1) s[mid] else (s[mid - 1] + s[mid]) / 2.0
    }

    /** Median over valid (>= 0) samples only; -1 is the "unavailable" sentinel. */
    fun medianValid(values: List<Double>): Double = median(values.filter { it >= 0 })

    /** Human-readable protocol line recorded at the report root. */
    fun protocolFor(suiteKind: String): String = when (suiteKind.uppercase(Locale.US)) {
        "FULL" -> "MicMask TtsBench-aligned: per-case 1 warmup + 3 measured, median over OK runs; " +
            "GenerationParams defaults (seed=0) recorded per run; plugged-in protocol; " +
            "variants[] = per (pack,threads) cold load + per-case medians + peak VmHWM"
        "QUICK" -> "compressed: 1 warmup per (pack,threads) load + short x3/long x2 measured, median over OK runs"
        "SINGLE" -> "single exploratory run: no warmup, no repeats, not a measured suite run"
        else -> "unknown suite kind"
    }

    /** Flag the OK measured run whose total synth time is the case median (MicMask's middle-WAV pick). */
    fun markMedianRuns(runs: List<RunRecord>) {
        runs.forEach { it.isMedianRun = false }
        runs.filter { !it.warmup && it.status == RunStatus.OK }
            .groupBy { Triple(it.packName, it.threads, it.corpusId) }
            .values
            .forEach { rs ->
                val valid = rs.filter { it.timings.totalSynthMs > 0 }.sortedBy { it.timings.totalSynthMs }
                if (valid.isNotEmpty()) valid[valid.size / 2].isMedianRun = true
            }
    }

    /**
     * MicMask `backends[]` analogue (additive, schema v2): one entry per
     * (pack, threads) variant with the cold load time, the variant peak VmHWM
     * (fresh probe process per variant, so no clear_refs reset is needed;
     * max over all runs incl. warmup), and per-case medians over OK measured
     * runs with raw runs (warmup flagged) attached.
     */
    fun variantsJson(runs: List<RunRecord>): JSONArray {
        val out = JSONArray()
        val byVariant = runs.groupBy { it.packName to it.threads }
        for ((key, vrs) in byVariant.entries.sortedWith(compareBy({ it.key.first }, { it.key.second }))) {
            val first = vrs.first()
            val casesArr = JSONArray()
            for ((corpusId, crs) in vrs.groupBy { it.corpusId }.entries.sortedBy { it.key }) {
                val measured = crs.filter { !it.warmup }
                val ok = measured.filter { it.status == RunStatus.OK }
                val cFirst = crs.first()
                fun med(f: (RunRecord) -> Double): Double = medianValid(ok.map(f))
                val case = JSONObject()
                    .put("id", corpusId)
                    .put("chars", cFirst.text.length)
                    .put("text", cFirst.text)
                    .put("okCount", ok.size)
                    .put("plannedCount", measured.size)
                    .put("warmupCount", crs.count { it.warmup })
                    .put("synthMs", med { it.timings.totalSynthMs.toDouble() })
                    .put("rtf", med { it.rtf })
                    .put("firstChunkMs", med { it.timings.firstChunkMs.toDouble() })
                    .put("ttfaMs", med { it.ttfaMs.toDouble() })
                    .put("audioS", med { it.audioDurationS })
                    .put("frames", med { it.frames.toDouble() })
                    .put("msPerFrame", med { it.msPerFrame })
                    .put("stageMs", JSONObject()
                        .put("frontendMs", med { it.timings.frontendMs.toDouble() })
                        .put("prefillMs", med { it.timings.prefillMs.toDouble() })
                        .put("decodeMs", med { it.timings.decodeMs.toDouble() })
                        .put("vocoderMs", med { it.timings.vocoderMs.toDouble() }))
                val rawArr = JSONArray()
                crs.forEach { rawArr.put(it.toJson()) }
                case.put("runs", rawArr)
                casesArr.put(case)
            }
            out.put(JSONObject()
                .put("packName", key.first)
                .put("packType", first.packType)
                .put("precisionDir", first.precisionDir)
                .put("threads", key.second)
                .put("mode", first.mode)
                .put("loadMs", vrs.map { it.timings.loadMs }.firstOrNull { it >= 0 } ?: -1L)
                .put("peakReset", "fresh-process")
                .put("peakVmHwmMb", vrs.map { it.memory.vmHwmMb }.filter { it >= 0 }.maxOrNull() ?: -1.0)
                .put("cases", casesArr))
        }
        return out
    }

    fun toJson(device: DeviceInfo, header: SuiteHeader, runs: List<RunRecord>): String {
        markMedianRuns(runs)
        val packsArr = JSONArray()
        header.packs.forEach { p ->
            val m = p.manifest
            // Reuse the manifest's own JSON shape (files/source pins), then add
            // the report-side fields. Manifest-less packs get empty defaults.
            val entry = m?.toJson() ?: JSONObject()
                .put("type", p.type)
                .put("precisionDir", p.precisionDir)
                .put("sourceRepo", "")
                .put("sourceRevision", "")
                .put("license", "")
                .put("files", JSONArray())
            packsArr.put(
                entry
                    .put("name", p.name)
                    .put("totalBytes", p.totalBytes)
            )
        }
        val runsArr = JSONArray()
        runs.forEach { runsArr.put(it.toJson()) }
        val thermalMax = runs.map { it.thermalAfter }.filter { it >= 0 }.maxOrNull() ?: -1
        val root = JSONObject()
            .put("schemaVersion", SCHEMA_VERSION)
            .put("app", "ttsbench")
            .put("suiteKind", header.suiteKind)
            .put("startedAt", header.startedAtIso)
            .put("finishedAt", header.finishedAtIso ?: JSONObject.NULL)
            .put("protocol", protocolFor(header.suiteKind))
            .put("thermalMax", thermalMax)
            .put("stateStart", header.stateStart?.toJson() ?: JSONObject.NULL)
            .put("stateEnd", header.stateEnd?.toJson() ?: JSONObject.NULL)
            .put("device", JSONObject()
                .put("manufacturer", device.manufacturer)
                .put("model", device.model)
                .put("device", device.device)
                .put("hardware", device.hardware)
                .put("soc", device.soc)
                .put("cpus", device.cpus)
                .put("totalRamMb", device.totalRamMb)
                .put("androidRelease", device.androidRelease)
                .put("sdkInt", device.sdkInt)
                .put("abis", JSONArray(device.abis))
                .put("deviceTier", device.deviceTier)
                .put("app", device.app)
                .put("ortVersion", device.ortVersion))
            .put("packs", packsArr)
            .put("executionProvider", header.executionProvider)
            .put("notes", JSONArray(header.notes))
            .put("variants", variantsJson(runs))
            .put("runs", runsArr)
        return root.toString(2)
    }

    /** perftest-compatible machine-greppable line (one per run); ttfaMs uses the MicMask fallback chain. */
    fun resultLine(r: RunRecord): String {
        fun f(v: Double) = if (v < 0) "FAIL" else "%.3f".format(Locale.US, v)
        return "RESULT|${r.packType}|${r.precisionDir}|${r.corpusId}|th${r.threads}|${r.status.name}" +
            "|totalMs=${r.timings.totalSynthMs}|loadMs=${r.timings.loadMs}" +
            "|ttfaMs=${r.ttfaMs}|rtf=${f(r.rtf)}|vmHwmMb=${f(r.memory.vmHwmMb)}"
    }

    fun toMarkdown(device: DeviceInfo, header: SuiteHeader, runs: List<RunRecord>): String {
        val sb = StringBuilder()
        sb.appendLine("# TTS Bench 报告（${header.suiteKind}）")
        sb.appendLine()
        sb.appendLine("- 时间：${header.startedAtIso}")
        sb.appendLine(
            "- 设备：${device.manufacturer} ${device.model}（SoC ${device.soc}，${device.cpus} 核，" +
                "总内存 ${device.totalRamMb} MiB，设备档次（按总内存推断）：${device.deviceTier}，" +
                "Android ${device.androidRelease} / SDK ${device.sdkInt}）"
        )
        sb.appendLine("- ORT：${device.ortVersion}（${header.executionProvider} EP）")
        header.packs.forEach { p ->
            val m = p.manifest
            sb.appendLine(
                "- 模型包：${p.name} = ${p.precisionDir}，${Storage.humanBytes(p.totalBytes)}" +
                    (if (m != null && m.sourceRepo.isNotEmpty()) "，来源 ${m.sourceRepo}@${m.sourceRevision.take(12)}，许可 ${m.license}" else "")
            )
        }
        sb.appendLine()
        // Warmups (recorded in FULL only) never enter any median below.
        val measured = runs.filter { !it.warmup }
        sb.appendLine("## Headline（生产形态：threads=4，中位数）")
        sb.appendLine()
        sb.appendLine("| 语料 | 文本字数 | 总合成(s) | RTF | 首块(ms) | 首帧(ms) | ms/帧 | VmHWM累计峰值(MiB) | 音频(s) |")
        sb.appendLine("|---|---|---|---|---|---|---|---|---|")
        // Headline = threads=4 samples of ONE INT4 pack only (never another
        // precision substituted under the production-headline label).
        val th4Ok = measured.filter { it.threads == 4 && it.status == RunStatus.OK }
        val headlinePack = th4Ok.firstOrNull { it.isInt4 }?.packName
        val headline = if (headlinePack == null) emptyList() else th4Ok.filter { it.packName == headlinePack }
        if (headlinePack != null) {
            sb.appendLine("- Headline pack：$headlinePack（INT4，threads=4，中位数；其余 pack/线程见附录）")
            val mixed = headline.groupBy { it.corpusId }.entries.any { (id, okRs) ->
                measured.count { it.packName == headlinePack && it.threads == 4 && it.corpusId == id } > okRs.size
            }
            if (mixed) {
                sb.appendLine("- 注意：部分语料的重复运行含失败项，下表的中位数仅取 OK 运行（OK 计数见附录状态列，失败明细见异常项）")
            }
            sb.appendLine()
        } else if (measured.any { it.threads == 4 }) {
            sb.appendLine("- Headline 不可用：无 INT4 threads=4 OK 运行（不以其他精度替代生产形态头条）")
            sb.appendLine()
        }
        if (headline.isEmpty()) {
            sb.appendLine("| （无 OK 运行） | | | | | | | | |")
        } else {
            headline.groupBy { it.corpusId }.entries.sortedBy { it.key }.forEach { (id, rs) ->
                val first = rs.first()
                sb.appendLine(
                    "| %s | %d | %.3f | %.3f | %d | %d | %.2f | %.0f | %.2f |".format(
                        Locale.US, id, first.text.length,
                        median(rs.map { it.timings.totalSynthMs / 1000.0 }),
                        medianValid(rs.map { it.rtf }),
                        medianValid(rs.map { it.ttfaMs.toDouble() }).toLong(),
                        medianValid(rs.map { it.timings.firstFrameMs.toDouble() }).toLong(),
                        medianValid(rs.map { it.msPerFrame }),
                        medianValid(rs.map { it.memory.vmHwmMb }),
                        median(rs.map { it.audioDurationS }),
                    )
                )
            }
        }
        sb.appendLine()
        sb.appendLine("## 全扫描附录")
        sb.appendLine()
        sb.appendLine("| 包 | 线程 | 语料 | 状态 | 总合成(s) | RTF | 首块(ms) | ms/帧 | VmHWM累计峰值(MiB) |")
        sb.appendLine("|---|---|---|---|---|---|---|---|---|")
        measured.groupBy { Triple(it.packName, it.threads, it.corpusId) }
            .entries
            .sortedWith(compareBy({ it.key.first }, { it.key.second }, { it.key.third }))
            .forEach { (k, rs) ->
                val ok = rs.filter { it.status == RunStatus.OK }
                if (ok.isEmpty()) {
                    sb.appendLine("| ${k.first} | ${k.second} | ${k.third} | ${rs.first().status.name} | | | | | |")
                } else {
                    val statusLabel = if (ok.size == rs.size) "OK" else "OK ${ok.size}/${rs.size}"
                    sb.appendLine(
                        "| %s | %d | %s | %s | %.3f | %.3f | %d | %.2f | %.0f |".format(
                            Locale.US, k.first, k.second, k.third, statusLabel,
                            median(ok.map { it.timings.totalSynthMs / 1000.0 }),
                            medianValid(ok.map { it.rtf }),
                            medianValid(ok.map { it.ttfaMs.toDouble() }).toLong(),
                            medianValid(ok.map { it.msPerFrame }),
                            medianValid(ok.map { it.memory.vmHwmMb }),
                        )
                    )
                }
            }
        // Memory/stage detail (medians over OK measured runs; FULL warmups are
        // excluded from the medians but count toward the variant VmHWM peak,
        // matching variants[].peakVmHwmMb). The peak is the max over ALL runs
        // of the variant (incl. warmup/SILENT; failure records carry the -1
        // sentinel and are filtered out below) so JSON and markdown agree.
        // VmHWM is a cumulative probe-process peak (monotonic per fresh
        // process per variant), so the detail column reports the variant
        // peak, not a per-corpus median of cumulative values; per-item raw
        // values stay in report.json.
        val variantVmHwmPeak = runs
            .groupBy { it.packName to it.threads }
            .mapValues { (_, rs) -> rs.map { it.memory.vmHwmMb }.filter { it >= 0 }.maxOrNull() ?: -1.0 }
        sb.appendLine()
        sb.appendLine("## 内存与阶段明细（中位数，OK 运行）")
        sb.appendLine()
        sb.appendLine("- VmHWM 为每个 probe 进程（每变体一个新进程）的累计峰值，下表取变体峰值；逐项原始值见 report.json。")
        sb.appendLine()
        sb.appendLine("| 包 | 线程 | 语料 | 加载(ms) | 帧数 | 前端(ms) | Prefill(ms) | Decode(ms) | Vocoder(ms) | PSSΔ(MiB) | VmRSS(MiB) | VmHWM变体峰值(MiB) | 原生堆峰值(MiB) | Java堆峰值(MiB) |")
        sb.appendLine("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        measured.groupBy { Triple(it.packName, it.threads, it.corpusId) }
            .entries
            .sortedWith(compareBy({ it.key.first }, { it.key.second }, { it.key.third }))
            .forEach { (k, rs) ->
                val ok = rs.filter { it.status == RunStatus.OK }
                if (ok.isNotEmpty()) {
                    sb.appendLine(
                        "| %s | %d | %s | %d | %d | %d | %d | %d | %d | %.1f | %.0f | %.0f | %.0f | %.0f |".format(
                            Locale.US, k.first, k.second, k.third,
                            medianValid(ok.map { it.timings.loadMs.toDouble() }).toLong(),
                            medianValid(ok.map { it.frames.toDouble() }).toLong(),
                            medianValid(ok.map { it.timings.frontendMs.toDouble() }).toLong(),
                            medianValid(ok.map { it.timings.prefillMs.toDouble() }).toLong(),
                            medianValid(ok.map { it.timings.decodeMs.toDouble() }).toLong(),
                            medianValid(ok.map { it.timings.vocoderMs.toDouble() }).toLong(),
                            medianValid(ok.map { it.memory.pssDeltaMb }),
                            medianValid(ok.map { it.memory.vmRssMb }),
                            variantVmHwmPeak[k.first to k.second] ?: -1.0,
                            medianValid(ok.map { it.memory.nativePeakMb }),
                            medianValid(ok.map { it.memory.javaPeakMb }),
                        )
                    )
                }
            }
        val failures = runs.filter { it.status != RunStatus.OK }
        if (failures.isNotEmpty()) {
            sb.appendLine()
            sb.appendLine("## 异常项")
            sb.appendLine()
            failures.forEach { r ->
                val tag = if (r.warmup) " (warmup)" else ""
                sb.appendLine("- ${r.packName} th${r.threads} ${r.corpusId} #${r.repeatIndex}$tag: ${r.status.name}" +
                    (r.error?.let { " — $it" } ?: ""))
            }
        }
        if (header.notes.isNotEmpty()) {
            sb.appendLine()
            sb.appendLine("## 备注")
            sb.appendLine()
            header.notes.forEach { sb.appendLine("- $it") }
        }
        return sb.toString()
    }
}
