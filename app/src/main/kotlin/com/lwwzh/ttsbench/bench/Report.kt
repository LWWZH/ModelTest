package com.lwwzh.ttsbench.bench

import com.lwwzh.ttsbench.tts.GenerationParams
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

/** Device fingerprint recorded with every suite (schema v1). */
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
)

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

/** One measured run (warmups are excluded from report runs). */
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
    var batteryBeforePct: Int = -1,
    var batteryAfterPct: Int = -1,
    var rms: Double = -1.0,
    var peakAbs: Double = -1.0,
    var clipped: Boolean = false,
    var wavFile: String? = null,
) {
    val rtf: Double
        get() = if (audioDurationS > 0 && timings.totalSynthMs > 0) {
            (timings.totalSynthMs / 1000.0) / audioDurationS
        } else -1.0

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
        .put("params", params.toJson())
        .put("status", status.name)
        .put("error", error ?: JSONObject.NULL)
        .put("timings", timings.toJson())
        .put("frames", frames)
        .put("audioDurationS", audioDurationS)
        .put("sampleRate", sampleRate)
        .put("rtf", rtf)
        .put("memory", memory.toJson())
        .put("cpuPercent", cpuPercent)
        .put("thermalBefore", thermalBefore)
        .put("thermalAfter", thermalAfter)
        .put("batteryBeforePct", batteryBeforePct)
        .put("batteryAfterPct", batteryAfterPct)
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
)

object ReportWriter {
    const val SCHEMA_VERSION = 1

    fun median(values: List<Double>): Double {
        if (values.isEmpty()) return -1.0
        val s = values.sorted()
        val mid = s.size / 2
        return if (s.size % 2 == 1) s[mid] else (s[mid - 1] + s[mid]) / 2.0
    }

    fun toJson(device: DeviceInfo, header: SuiteHeader, runs: List<RunRecord>): String {
        val packsArr = JSONArray()
        header.packs.forEach { p ->
            val m = p.manifest
            val filesArr = JSONArray()
            m?.files?.forEach { f ->
                filesArr.put(
                    JSONObject()
                        .put("path", f.path)
                        .put("size", f.size)
                        .put("sha256", f.sha256)
                )
            }
            packsArr.put(
                JSONObject()
                    .put("name", p.name)
                    .put("type", p.type)
                    .put("precisionDir", p.precisionDir)
                    .put("totalBytes", p.totalBytes)
                    .put("sourceRepo", m?.sourceRepo ?: "")
                    .put("sourceRevision", m?.sourceRevision ?: "")
                    .put("license", m?.license ?: "")
                    .put("files", filesArr)
            )
        }
        val runsArr = JSONArray()
        runs.forEach { runsArr.put(it.toJson()) }
        val root = JSONObject()
            .put("schemaVersion", SCHEMA_VERSION)
            .put("app", "ttsbench")
            .put("suiteKind", header.suiteKind)
            .put("startedAt", header.startedAtIso)
            .put("device", JSONObject()
                .put("manufacturer", device.manufacturer)
                .put("model", device.model)
                .put("soc", device.soc)
                .put("cpus", device.cpus)
                .put("totalRamMb", device.totalRamMb)
                .put("androidRelease", device.androidRelease)
                .put("sdkInt", device.sdkInt)
                .put("abis", JSONArray(device.abis))
                .put("ortVersion", device.ortVersion))
            .put("packs", packsArr)
            .put("executionProvider", header.executionProvider)
            .put("notes", JSONArray(header.notes))
            .put("runs", runsArr)
        return root.toString(2)
    }

    /** perftest-compatible machine-greppable line (one per run). */
    fun resultLine(r: RunRecord): String {
        fun f(v: Double) = if (v < 0) "FAIL" else "%.3f".format(Locale.US, v)
        return "RESULT|${r.packType}|${r.precisionDir}|${r.corpusId}|th${r.threads}|${r.status.name}" +
            "|totalMs=${r.timings.totalSynthMs}|loadMs=${r.timings.loadMs}" +
            "|ttfaMs=${r.timings.firstChunkMs}|rtf=${f(r.rtf)}|vmHwmMb=${f(r.memory.vmHwmMb)}"
    }

    fun toMarkdown(device: DeviceInfo, header: SuiteHeader, runs: List<RunRecord>): String {
        val sb = StringBuilder()
        sb.appendLine("# TTS Bench 报告（${header.suiteKind}）")
        sb.appendLine()
        sb.appendLine("- 时间：${header.startedAtIso}")
        sb.appendLine(
            "- 设备：${device.manufacturer} ${device.model}（SoC ${device.soc}，${device.cpus} 核，" +
                "总内存 ${device.totalRamMb} MiB，Android ${device.androidRelease} / SDK ${device.sdkInt}）"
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
        sb.appendLine("## Headline（生产形态：threads=4，中位数）")
        sb.appendLine()
        sb.appendLine("| 语料 | 文本字数 | 总合成(s) | RTF | 首块(ms) | 首帧(ms) | VmHWM(MiB) | 音频(s) |")
        sb.appendLine("|---|---|---|---|---|---|---|---|")
        // Headline = threads=4 samples of ONE pack (int4 preferred, never blended).
        val th4Ok = runs.filter { it.threads == 4 && it.status == RunStatus.OK }
        val headlinePack = th4Ok.firstOrNull { it.precisionDir.contains("int4", ignoreCase = true) }?.packName
            ?: th4Ok.firstOrNull()?.packName
        val headline = if (headlinePack == null) emptyList() else th4Ok.filter { it.packName == headlinePack }
        if (headlinePack != null) {
            sb.appendLine("- Headline pack：$headlinePack（threads=4，中位数；其余 pack/线程见附录）")
            sb.appendLine()
        }
        if (headline.isEmpty()) {
            sb.appendLine("| （无 OK 运行） | | | | | | | |")
        } else {
            headline.groupBy { it.corpusId }.entries.sortedBy { it.key }.forEach { (id, rs) ->
                val first = rs.first()
                sb.appendLine(
                    "| %s | %d | %.3f | %.3f | %d | %d | %.0f | %.2f |".format(
                        Locale.US, id, first.text.length,
                        median(rs.map { it.timings.totalSynthMs / 1000.0 }),
                        median(rs.map { it.rtf }),
                        median(rs.map { it.timings.firstChunkMs.toDouble() }).toLong(),
                        median(rs.map { it.timings.firstFrameMs.toDouble() }).toLong(),
                        median(rs.map { it.memory.vmHwmMb }),
                        median(rs.map { it.audioDurationS }),
                    )
                )
            }
        }
        sb.appendLine()
        sb.appendLine("## 全扫描附录")
        sb.appendLine()
        sb.appendLine("| 包 | 线程 | 语料 | 状态 | 总合成(s) | RTF | 首块(ms) | VmHWM(MiB) |")
        sb.appendLine("|---|---|---|---|---|---|---|---|")
        runs.groupBy { Triple(it.packName, it.threads, it.corpusId) }
            .entries
            .sortedWith(compareBy({ it.key.first }, { it.key.second }, { it.key.third }))
            .forEach { (k, rs) ->
                val ok = rs.filter { it.status == RunStatus.OK }
                if (ok.isEmpty()) {
                    sb.appendLine("| ${k.first} | ${k.second} | ${k.third} | ${rs.first().status.name} | | | | |")
                } else {
                    sb.appendLine(
                        "| %s | %d | %s | OK | %.3f | %.3f | %d | %.0f |".format(
                            Locale.US, k.first, k.second, k.third,
                            median(ok.map { it.timings.totalSynthMs / 1000.0 }),
                            median(ok.map { it.rtf }),
                            median(ok.map { it.timings.firstChunkMs.toDouble() }).toLong(),
                            median(ok.map { it.memory.vmHwmMb }),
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
                sb.appendLine("- ${r.packName} th${r.threads} ${r.corpusId} #${r.repeatIndex}: ${r.status.name}" +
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
