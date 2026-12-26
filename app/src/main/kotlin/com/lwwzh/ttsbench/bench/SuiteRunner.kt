package com.lwwzh.ttsbench.bench

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import com.lwwzh.ttsbench.probe.ItemError
import com.lwwzh.ttsbench.probe.LoadError
import com.lwwzh.ttsbench.probe.ProbeClient
import com.lwwzh.ttsbench.tts.GenerationParams
import java.io.File
import java.io.FileInputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Sequential suite executor: groups the plan by (pack, threads), loads each
 * group in a fresh probe process, runs warmup+repeats, records failures
 * without aborting, and writes report.json/summary.md/log.txt + zip bundle.
 * All callbacks arrive on the main thread (ProbeClient guarantees it).
 */
class SuiteRunner(
    private val context: Context,
    private val client: ProbeClient,
    private val log: (String) -> Unit,
) {
    @Volatile var stopped: Boolean = false

    private val logLines = ArrayList<String>()
    private val records = ArrayList<RunRecord>()
    private var wakeLock: PowerManager.WakeLock? = null
    private var ortVersion: String = "unknown"
    private var currentLoadMs: Long = -1
    private var startedAtIso: String = isoNow()

    private fun logLine(s: String) {
        logLines += s
        log(s)
    }

    fun run(
        plan: List<PlanItem>,
        packsByName: Map<String, PackInfo>,
        outDir: File?, // null = single-run mode (wav path comes from singleWav)
        singleWav: File? = null,
        suiteKind: String = "SINGLE",
        notes: List<String> = emptyList(),
        onProgress: (label: String, frames: Int) -> Unit = { _, _ -> },
        onItem: (RunRecord) -> Unit = {},
        onDone: (runs: List<RunRecord>, zip: File?) -> Unit,
    ) {
        stopped = false
        records.clear()
        logLines.clear()
        startedAtIso = isoNow()
        singleMode = outDir == null
        this.plan = plan
        this.packsByName = packsByName
        this.outDir = outDir
        this.singleWavFile = singleWav
        this.suiteKind = suiteKind
        this.notes = notes
        this.onProgress = onProgress
        this.onItem = onItem
        this.onDone = onDone
        groups = plan.groupBy { it.packName to it.threads }.entries.map { it.value }
        acquireWakeLock()
        logLine("suite $suiteKind: ${plan.size} plan items (${SuitePlanner.measuredCount(plan)} measured)")
        nextGroup(0)
    }

    private lateinit var plan: List<PlanItem>
    private lateinit var packsByName: Map<String, PackInfo>
    private var outDir: File? = null
    private var singleWavFile: File? = null
    private var singleMode: Boolean = false
    private var suiteKind: String = "SINGLE"
    private var notes: List<String> = emptyList()
    private var onProgress: (String, Int) -> Unit = { _, _ -> }
    private var onItem: (RunRecord) -> Unit = {}
    private var onDone: (List<RunRecord>, File?) -> Unit = { _, _ -> }
    private var groups: List<List<PlanItem>> = emptyList()
    private val verifiedPacks = HashSet<String>()

    private fun nextGroup(index: Int) {
        if (stopped || index >= groups.size) {
            finish()
            return
        }
        val group = groups[index]
        val first = group.first()
        val pack = packsByName[first.packName]
        if (pack == null) {
            logLine("unknown pack ${first.packName} - skipping group")
            failRemaining(group, 0, "pack not found: ${first.packName}")
            nextGroup(index + 1)
            return
        }
        if (first.packName !in verifiedPacks) {
            logLine("verifying pack ${pack.name} (${Storage.humanBytes(pack.totalBytes)})...")
            val v = pack.verify()
            logLine("pack verify: ${v.summary}")
            if (!v.ok) {
                failRemaining(group, 0, "pack verify failed: ${v.summary}")
                nextGroup(index + 1)
                return
            }
            verifiedPacks += first.packName
        }
        loadGroup(index, group, restartCount = 0)
    }

    private fun loadGroup(index: Int, group: List<PlanItem>, restartCount: Int) {
        val first = group.first()
        val pack = packsByName[first.packName]!!
        logLine("loading ${pack.name} (${pack.precisionDir}) threads=${first.threads} in probe...")
        client.startVariant(pack.dir, pack.precisionDir, first.threads) { res ->
            res.onSuccess { load ->
                ortVersion = load.ortVersion
                currentLoadMs = load.loadMs
                logLine(
                    "probe ready pid=${load.pid} load=${load.loadMs}ms ort=$ortVersion " +
                        "speakers=${load.speakers.size} languages=${load.languages.size}"
                )
                runItems(index, group, 0, restartCount)
            }
            res.onFailure { e ->
                val desc = describeLoadError(e)
                logLine("probe load FAILED ($desc)")
                failRemaining(group, 0, "probe load failed: $desc")
                client.shutdown { nextGroup(index + 1) }
            }
        }
    }

    private fun runItems(index: Int, group: List<PlanItem>, pos: Int, restarts: Int) {
        if (stopped) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        if (pos >= group.size) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        val item = group[pos]
        val pack = packsByName[item.packName]!!
        val wavFile: File = when {
            singleMode -> singleWavFile!!
            item.warmup -> File(outDir, "runs/warmup_${item.corpusItem.id}_th${item.threads}.wav")
            else -> File(outDir, "runs/${item.corpusItem.id}_th${item.threads}_r${item.repeatIndex}.wav")
        }
        wavFile.parentFile?.mkdirs()
        val label = "${item.packName} th${item.threads} ${item.corpusItem.id}" +
            if (item.warmup) " warmup" else " r${item.repeatIndex}"
        logLine("run $label (${item.corpusItem.text.length} chars, ${item.corpusItem.language}/${item.corpusItem.speaker})")
        val batteryBefore = batteryPct(context)
        client.runItem(
            text = item.corpusItem.text,
            language = item.corpusItem.language,
            speaker = item.corpusItem.speaker,
            params = GenerationParams(),
            wavFile = wavFile,
            timeoutMs = SuitePlanner.timeoutMsFor(item),
            onProgress = { frames -> onProgress(label, frames) },
        ) { res ->
            val batteryAfter = batteryPct(context)
            res.onSuccess { outcome ->
                if (item.warmup) {
                    wavFile.delete()
                    logLine(
                        "warmup done: total=${outcome.totalMs}ms frontend=${outcome.frontendMs} " +
                            "prefill=${outcome.prefillMs} decode=${outcome.decodeMs} vocoder=${outcome.vocoderMs} " +
                            "frames=${outcome.frames}"
                    )
                    runItems(index, group, pos + 1, restarts)
                } else {
                    val record = RunRecord(
                        packName = pack.name,
                        packType = pack.type,
                        precisionDir = pack.precisionDir,
                        corpusId = item.corpusItem.id,
                        text = item.corpusItem.text,
                        language = item.corpusItem.language,
                        speaker = item.corpusItem.speaker,
                        threads = item.threads,
                        repeatIndex = item.repeatIndex,
                        params = GenerationParams(),
                        status = if (outcome.silent) "SILENT" else "OK",
                        frames = outcome.frames,
                        audioDurationS = outcome.durationS,
                        sampleRate = outcome.sampleRate,
                        batteryBeforePct = batteryBefore,
                        batteryAfterPct = batteryAfter,
                        thermalBefore = outcome.thermalBefore,
                        thermalAfter = outcome.thermalAfter,
                        cpuPercent = outcome.cpuPercent,
                        rms = outcome.rms,
                        peakAbs = outcome.peakAbs,
                        clipped = outcome.clipped,
                        wavFile = wavFile.name,
                    ).apply {
                        timings.loadMs = currentLoadMs
                        timings.frontendMs = outcome.frontendMs
                        timings.prefillMs = outcome.prefillMs
                        timings.decodeMs = outcome.decodeMs
                        timings.vocoderMs = outcome.vocoderMs
                        timings.totalSynthMs = outcome.totalMs
                        timings.firstFrameMs = outcome.firstFrameMs
                        timings.firstChunkMs = outcome.firstChunkMs
                        memory.pssBeforeMb = outcome.pssBeforeMb
                        memory.pssAfterMb = outcome.pssAfterMb
                        memory.vmHwmMb = outcome.vmHwmMb
                        memory.vmRssMb = outcome.vmRssMb
                        memory.nativePeakMb = outcome.nativePeakMb
                        memory.javaPeakMb = outcome.javaPeakMb
                    }
                    records += record
                    onItem(record)
                    logLine(ReportWriter.resultLine(record))
                    runItems(index, group, pos + 1, restarts)
                }
            }
            res.onFailure { e ->
                val (status, desc) = describeItemError(e)
                logLine("run $label FAILED status=$status : ${desc.take(300)}")
                var recorded = false
                if (!item.warmup) {
                    val pack2 = pack
                    val record = RunRecord(
                        packName = pack2.name,
                        packType = pack2.type,
                        precisionDir = pack2.precisionDir,
                        corpusId = item.corpusItem.id,
                        text = item.corpusItem.text,
                        language = item.corpusItem.language,
                        speaker = item.corpusItem.speaker,
                        threads = item.threads,
                        repeatIndex = item.repeatIndex,
                        params = GenerationParams(),
                        status = status,
                        error = desc.take(1000),
                        batteryBeforePct = batteryBefore,
                        batteryAfterPct = batteryAfter,
                    )
                    records += record
                    onItem(record)
                    recorded = true
                }
                // Probe state is unknown after a failure: restart the group
                // process before continuing (bounded restarts per group).
                val retryPos = if (!recorded) pos else pos + 1
                restartGroup(index, group, retryPos, restarts, desc)
            }
        }
    }

    private fun restartGroup(index: Int, group: List<PlanItem>, retryPos: Int, restarts: Int, cause: String) {
        if (stopped) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        if (restarts >= 2) {
            logLine("restart budget exhausted (${cause.take(120)}); failing remaining group items")
            failRemaining(group, retryPos, "probe restart budget exhausted after: ${cause.take(200)}")
            client.shutdown { nextGroup(index + 1) }
            return
        }
        logLine("restarting probe (restart ${restarts + 1})...")
        client.shutdown {
            loadGroupWithResume(index, group, retryPos, restarts + 1)
        }
    }

    private fun loadGroupWithResume(index: Int, group: List<PlanItem>, resumePos: Int, restarts: Int) {
        val first = group.first()
        val pack = packsByName[first.packName]!!
        client.startVariant(pack.dir, pack.precisionDir, first.threads) { res ->
            res.onSuccess { load ->
                ortVersion = load.ortVersion
                currentLoadMs = load.loadMs
                logLine("probe reloaded pid=${load.pid} load=${load.loadMs}ms")
                runItems(index, group, resumePos, restarts)
            }
            res.onFailure { e ->
                val desc = describeLoadError(e)
                logLine("probe reload FAILED ($desc)")
                failRemaining(group, resumePos, "probe reload failed: $desc")
                client.shutdown { nextGroup(index + 1) }
            }
        }
    }

    private fun failRemaining(group: List<PlanItem>, fromPos: Int, error: String) {
        for (i in fromPos until group.size) {
            val item = group[i]
            if (item.warmup) continue
            val pack = packsByName[item.packName]
            val record = RunRecord(
                packName = item.packName,
                packType = pack?.type ?: "unknown",
                precisionDir = pack?.precisionDir ?: "",
                corpusId = item.corpusItem.id,
                text = item.corpusItem.text,
                language = item.corpusItem.language,
                speaker = item.corpusItem.speaker,
                threads = item.threads,
                repeatIndex = item.repeatIndex,
                params = GenerationParams(),
                status = "FAIL",
                error = error,
            )
            records += record
            onItem(record)
        }
    }

    private fun finish() {
        releaseWakeLock()
        var zip: File? = null
        val out = outDir
        if (!singleMode && out != null) {
            try {
                out.mkdirs()
                val device = deviceInfo(context, ortVersion)
                val header = SuiteHeader(
                    suiteKind = suiteKind,
                    startedAtIso = startedAtIso,
                    packs = packsByName.values.toList(),
                    notes = notes,
                )
                File(out, "report.json").writeText(
                    ReportWriter.toJson(device, header, records), Charsets.UTF_8
                )
                File(out, "summary.md").writeText(
                    ReportWriter.toMarkdown(device, header, records), Charsets.UTF_8
                )
                File(out, "log.txt").writeText(logLines.joinToString("\n"), Charsets.UTF_8)
                val deviceTxt = buildString {
                    appendLine("manufacturer=${device.manufacturer}")
                    appendLine("model=${device.model}")
                    appendLine("soc=${device.soc}")
                    appendLine("cpus=${device.cpus}")
                    appendLine("totalRamMb=${device.totalRamMb}")
                    appendLine("android=${device.androidRelease} sdk=${device.sdkInt}")
                    appendLine("abis=${device.abis.joinToString(",")}")
                    appendLine("ort=${device.ortVersion}")
                }
                File(out, "device.txt").writeText(deviceTxt, Charsets.UTF_8)
                zip = File(out.parentFile, out.name + ".zip")
                zipDirectory(out, zip)
                logLine("bundle written: ${zip.absolutePath}")
            } catch (e: Exception) {
                logLine("report write FAILED: ${e.stackTraceToString().take(500)}")
            }
        }
        val done = onDone
        val runsCopy = ArrayList(records)
        // singleMode: caller reads wav from singleWavFile directly
        done(runsCopy, zip)
    }

    private fun describeLoadError(e: Throwable): String = when (e) {
        is LoadError.MessageError -> "${e.stage}: ${e.detailMessage.take(600)}"
        is LoadError.Died -> e.detail
        is LoadError.Timeout -> "load timeout"
        else -> e.toString().take(600)
    }

    private fun describeItemError(e: Throwable): Pair<String, String> {
        return when (e) {
            is ItemError.MessageError -> "FAIL" to "${e.stage}: ${e.detailMessage.take(800)}"
            is ItemError.Died -> "CRASH" to e.detail
            is ItemError.Timeout -> "TIMEOUT" to "item timeout"
            else -> "FAIL" to e.toString().take(800)
        }
    }

    private fun acquireWakeLock() {
        try {
            val pm = context.getSystemService(PowerManager::class.java)
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ttsbench:suite")
            wakeLock?.acquire(6 * 60 * 60 * 1000L)
        } catch (e: Exception) { }
    }

    private fun releaseWakeLock() {
        try {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        } catch (e: Exception) { }
        wakeLock = null
    }

    companion object {
        fun isoNow(): String {
            val fmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            fmt.timeZone = TimeZone.getTimeZone("UTC")
            return fmt.format(Date())
        }

        fun batteryPct(context: Context): Int {
            return try {
                val intent = context.registerReceiver(
                    null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)
                )
                val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
                val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
                if (level < 0 || scale <= 0) -1 else level * 100 / scale
            } catch (e: Exception) {
                -1
            }
        }

        fun deviceInfo(context: Context, ortVersion: String): DeviceInfo {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
            val mem = android.app.ActivityManager.MemoryInfo()
            am.getMemoryInfo(mem)
            val soc = if (Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL.isNotEmpty()) {
                Build.SOC_MODEL
            } else {
                listOf(Build.HARDWARE, Build.BOARD, Build.DEVICE).firstOrNull { it.isNotEmpty() } ?: "unknown"
            }
            return DeviceInfo(
                manufacturer = Build.MANUFACTURER ?: "",
                model = Build.MODEL ?: "",
                soc = soc,
                cpus = Runtime.getRuntime().availableProcessors(),
                totalRamMb = mem.totalMem / (1024 * 1024),
                androidRelease = Build.VERSION.RELEASE ?: "",
                sdkInt = Build.VERSION.SDK_INT,
                abis = Build.SUPPORTED_ABIS.toList(),
                ortVersion = ortVersion,
            )
        }

        fun zipDirectory(dir: File, zip: File) {
            zip.parentFile?.mkdirs()
            ZipOutputStream(zip.outputStream()).use { zos ->
                dir.walkTopDown().filter { it.isFile }.forEach { file ->
                    val rel = file.relativeTo(dir).path.replace("\\", "/")
                    zos.putNextEntry(ZipEntry(rel))
                    FileInputStream(file).use { it.copyTo(zos) }
                    zos.closeEntry()
                }
            }
        }
    }
}

