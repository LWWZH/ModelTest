package com.lwwzh.ttsbench.bench

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import com.lwwzh.ttsbench.probe.ItemError
import com.lwwzh.ttsbench.probe.ItemOutcome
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

/** Battery snapshot for guard checks (+ temperature for the report, MicMask TtsBench parity). */
data class BatteryState(val percent: Int, val plugged: Boolean, val tempC: Double = -1.0)

/**
 * One suite (or single-run) execution request. Bundles the parameters that
 * used to travel as a 10-argument run() signature.
 */
data class SuiteRequest(
    val plan: List<PlanItem>,
    val packsByName: Map<String, PackInfo>,
    val outDir: File?, // null = single-run mode (wav path comes from singleWav)
    val singleWav: File? = null,
    val suiteKind: SuiteKind = SuiteKind.SINGLE,
    val notes: List<String> = emptyList(),
    val onProgress: (label: String, frames: Int) -> Unit = { _, _ -> },
    val onItem: (RunRecord) -> Unit = {},
    val onDone: (runs: List<RunRecord>, zip: File?) -> Unit,
)

/**
 * Sequential suite executor: groups the plan by (pack, threads), loads each
 * group in a fresh probe process (with a warmup item first, also after a
 * mid-group restart), runs warmup+repeats, records failures without
 * aborting, and writes report.json/summary.md/log.txt + zip bundle.
 * Pack verification (full sha256) and zipping run off the main thread.
 */
class SuiteRunner(
    private val context: Context,
    private val client: ProbeClient,
    private val log: (String) -> Unit,
) {
    @Volatile var stopped: Boolean = false

    private val mainHandler = Handler(Looper.getMainLooper())
    private val logLines = ArrayList<String>()
    private val records = ArrayList<RunRecord>()
    private var wakeLock: PowerManager.WakeLock? = null
    private var ortVersion: String = "unknown"
    private var currentLoadMs: Long = -1
    private var currentMode: String = "unknown"
    private var startedAtIso: String = isoNow()
    private var stateStart: DeviceStateSnapshot? = null
    private var active: Boolean = false

    private fun logLine(s: String) {
        logLines += s
        log(s)
    }

    fun run(request: SuiteRequest) {
        if (active) {
            logLine("suite already running - ignored")
            return
        }
        active = true
        stopped = false
        records.clear()
        logLines.clear()
        verifiedPacks.clear()
        startedAtIso = isoNow()
        stateStart = deviceStateSnapshot()
        singleMode = request.outDir == null
        this.plan = request.plan
        this.packsByName = request.packsByName
        this.outDir = request.outDir
        this.singleWavFile = request.singleWav
        this.suiteKind = request.suiteKind
        this.notes = request.notes
        this.onProgress = request.onProgress
        this.onItem = request.onItem
        this.onDone = request.onDone
        groups = request.plan.groupBy { it.packName to it.threads }.entries.map { it.value }
        acquireWakeLock()
        logLine("suite $suiteKind: ${request.plan.size} plan items (${SuitePlanner.measuredCount(request.plan)} measured)")
        val batteryAtStart = batteryState(context)
        if (!batteryAtStart.plugged) {
            logLine(
                "WARNING: device unplugged (${batteryAtStart.percent}%) - protocol requires " +
                    "plugged-in running; plugged state is recorded per run in report.json " +
                    "(the <20% unplugged guard below still aborts remaining work)"
            )
        }
        if (suiteKind == SuiteKind.FULL &&
            request.packsByName.values.none { it.precisionDir.contains("fp16", ignoreCase = true) }
        ) {
            logLine(
                "WARNING: FULL appendix has no FP16 pack installed - the scan will cover " +
                    "installed packs x threads only. Build FP16 with: python tools/make_pack.py --precision cpu_fp16"
            )
        }
        nextGroup(0)
    }

    private lateinit var plan: List<PlanItem>
    private lateinit var packsByName: Map<String, PackInfo>
    private var outDir: File? = null
    private var singleWavFile: File? = null
    private var singleMode: Boolean = false
    private var suiteKind: SuiteKind = SuiteKind.SINGLE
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
        // Never stamp a previous variant's load time/mode onto this group's records.
        currentLoadMs = -1
        currentMode = "unknown"
        val pack = packsByName[first.packName]
        if (pack == null) {
            logLine("unknown pack ${first.packName} - skipping group")
            failRemaining(group, RunStatus.FAIL, "pack not found: ${first.packName}")
            nextGroup(index + 1)
            return
        }
        if (first.packName !in verifiedPacks) {
            logLine("verifying pack ${pack.name} (${Storage.humanBytes(pack.totalBytes)}, background)...")
            Thread({
                val v = pack.verify()
                mainHandler.post {
                    logLine("pack verify: ${v.summary}")
                    if (!v.ok) {
                        failRemaining(group, RunStatus.FAIL, "pack verify failed: ${v.summary}")
                        nextGroup(index + 1)
                    } else {
                        verifiedPacks += first.packName
                        loadGroup(index, group, group, restartCount = 0)
                    }
                }
            }, "pack-verify").start()
            return
        }
        loadGroup(index, group, group, restartCount = 0)
    }

    private fun loadGroup(index: Int, group: List<PlanItem>, work: List<PlanItem>, restartCount: Int) {
        val first = group.first()
        val pack = packsByName[first.packName]!!
        logLine("loading ${pack.name} (${pack.precisionDir}) threads=${first.threads} in probe...")
        client.startVariant(pack.dir, first.threads) { res ->
            res.onSuccess { load ->
                ortVersion = load.ortVersion
                currentLoadMs = load.loadMs
                currentMode = load.modes.firstOrNull() ?: "unknown"
                logLine(
                    "probe ready pid=${load.pid} load=${load.loadMs}ms ort=$ortVersion " +
                        "mode=$currentMode speakers=${load.speakers.size} languages=${load.languages.size}"
                )
                runItems(index, group, work, restartCount)
            }
            res.onFailure { e ->
                val desc = describeLoadError(e)
                val status = loadFailureStatus(e)
                logLine("probe load FAILED ($desc) -> recording remaining items as $status")
                failRemaining(work, status, "probe load failed: $desc")
                client.shutdown { nextGroup(index + 1) }
            }
        }
    }

    private fun runItems(index: Int, group: List<PlanItem>, work: List<PlanItem>, restarts: Int) {
        if (stopped) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        if (work.isEmpty()) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        // Thermal guard: pause between items while SEVERE (max 5 min).
        val thermal = thermalStatus(context)
        if (thermal >= 3) {
            pauseThermal(index, group, work, restarts, waitedMs = 0)
            return
        }
        // Battery guard: unplugged + <20% aborts the remaining work.
        val battery = batteryState(context)
        if (battery.percent in 0..19 && !battery.plugged) {
            logLine("battery guard: ${battery.percent}% unplugged - aborting remaining work")
            failRemaining(work, RunStatus.FAIL, "battery ${battery.percent}% unplugged (guard abort)")
            client.shutdown { nextGroup(index + 1) }
            return
        }

        val item = work.first()
        val rest = work.drop(1)
        val pack = packsByName[item.packName]!!
        val wavOut: File = wavFileFor(item)
        wavOut.parentFile?.mkdirs()
        val label = "${item.packName} th${item.threads} ${item.corpusItem.id}" +
            if (item.warmup) " warmup" else " r${item.repeatIndex}"
        logLine("run $label (${item.corpusItem.text.length} chars, ${item.corpusItem.language}/${item.corpusItem.speaker})")
        val batteryBefore = batteryState(context)
        val headroomBefore = DeviceStatus.thermalHeadroom(context)
        client.runItem(
            text = item.corpusItem.text,
            language = item.corpusItem.language,
            speaker = item.corpusItem.speaker,
            params = GenerationParams(),
            wavFile = wavOut,
            timeoutMs = SuitePlanner.timeoutMsFor(item),
            onProgress = { frames -> onProgress(label, frames) },
        ) { res ->
            val batteryAfter = batteryState(context)
            val headroomAfter = DeviceStatus.thermalHeadroom(context)
            res.onSuccess { outcome ->
                if (item.warmup) {
                    wavOut.delete()
                    logLine(
                        "warmup done: total=${outcome.totalMs}ms frontend=${outcome.frontendMs} " +
                            "prefill=${outcome.prefillMs} decode=${outcome.decodeMs} vocoder=${outcome.vocoderMs} " +
                            "frames=${outcome.frames}"
                    )
                    // FULL records warmup runs like MicMask's raw runs (flagged
                    // warmup=true, WAV discarded, never sent to the UI); QUICK
                    // warmups stay unrecorded as before.
                    if (suiteKind == SuiteKind.FULL) {
                        val record = baseRecord(item, pack)
                        fillOutcomeRecord(record, outcome, batteryBefore, batteryAfter, headroomBefore, headroomAfter, wavName = null)
                        records += record
                    }
                    runItems(index, group, rest, restarts)
                } else {
                    val record = baseRecord(item, pack)
                    fillOutcomeRecord(record, outcome, batteryBefore, batteryAfter, headroomBefore, headroomAfter, wavName = wavOut.name)
                    records += record
                    onItem(record)
                    logLine(ReportWriter.resultLine(record))
                    runItems(index, group, rest, restarts)
                }
            }
            res.onFailure { e ->
                val (status, desc) = describeItemError(e)
                logLine("run $label FAILED status=$status : ${desc.take(300)}")
                // Measured failures always record; FULL warmup failures record
                // too (flagged). Warmups never go to the UI / RESULT line.
                if (!item.warmup || suiteKind == SuiteKind.FULL) {
                    val record = baseRecord(item, pack).apply {
                        this.status = status
                        error = desc.take(1000)
                        batteryBeforePct = batteryBefore.percent
                        batteryAfterPct = batteryAfter.percent
                        batteryTempBeforeC = batteryBefore.tempC
                        batteryTempAfterC = batteryAfter.tempC
                        pluggedBefore = batteryBefore.plugged
                        pluggedAfter = batteryAfter.plugged
                        thermalHeadroomBefore = headroomBefore
                        thermalHeadroomAfter = headroomAfter
                        timings.loadMs = currentLoadMs
                    }
                    records += record
                    if (!item.warmup) {
                        onItem(record)
                        logLine(ReportWriter.resultLine(record))
                    }
                }
                // Probe state is unknown after a failure: restart the group
                // process before continuing (bounded restarts per group,
                // warmup re-run first in the fresh process). A failed warmup
                // retries the same work item; a failed measured run advances.
                val nextWork = if (item.warmup) work else rest
                // A FULL warmup failure was just recorded above and heads
                // nextWork; if the restart budget is exhausted it must not be
                // recorded again by failRemaining (phantom duplicate attempt).
                val headAlreadyRecorded = item.warmup && suiteKind == SuiteKind.FULL
                restartGroup(index, group, nextWork, restarts, status, desc, headAlreadyRecorded)
            }
        }
    }

    private fun pauseThermal(index: Int, group: List<PlanItem>, work: List<PlanItem>, restarts: Int, waitedMs: Long) {
        if (stopped) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        val thermal = thermalStatus(context)
        if (thermal < 3) {
            logLine("thermal recovered (status=$thermal) after ${waitedMs}ms pause")
            runItems(index, group, work, restarts)
            return
        }
        if (waitedMs >= 300_000) {
            logLine("thermal guard: still SEVERE (status=$thermal) after 5 min - aborting remaining work")
            failRemaining(work, RunStatus.FAIL, "thermal severe after 5 min pause (status=$thermal)")
            client.shutdown { nextGroup(index + 1) }
            return
        }
        if (waitedMs == 0L) logLine("thermal SEVERE (status=$thermal) - pausing between items...")
        mainHandler.postDelayed({ pauseThermal(index, group, work, restarts, waitedMs + 30_000) }, 30_000)
    }

    private fun restartGroup(
        index: Int,
        group: List<PlanItem>,
        nextWork: List<PlanItem>,
        restarts: Int,
        lastStatus: RunStatus,
        cause: String,
        headAlreadyRecorded: Boolean = false,
    ) {
        if (stopped) {
            client.shutdown { nextGroup(index + 1) }
            return
        }
        if (restarts >= 2) {
            logLine("restart budget exhausted (${cause.take(120)}); failing remaining group items as $lastStatus")
            val remaining = if (headAlreadyRecorded) nextWork.drop(1) else nextWork
            failRemaining(remaining, lastStatus, "probe restart budget exhausted after: ${cause.take(200)}")
            client.shutdown { nextGroup(index + 1) }
            return
        }
        logLine("restarting probe (restart ${restarts + 1})...")
        client.shutdown {
            loadGroup(index, group, withWarmup(group, nextWork), restarts + 1)
        }
    }

    /**
     * Prepend a warmup item so a fresh process is warmed before measured
     * repeats: the warmup matching the next corpus item (FULL has one per
     * corpus item), falling back to the group's first warmup (QUICK).
     */
    private fun withWarmup(group: List<PlanItem>, work: List<PlanItem>): List<PlanItem> {
        val first = work.firstOrNull() ?: return work
        if (first.warmup) return work
        val warm = group.firstOrNull {
            it.warmup && it.packName == first.packName && it.threads == first.threads &&
                it.corpusItem.id == first.corpusItem.id
        } ?: group.firstOrNull { it.warmup } ?: return work
        return listOf(warm) + work
    }

    /** MicMask TtsBench-style before/after state snapshot (thermal + headroom + battery). */
    private fun deviceStateSnapshot(): DeviceStateSnapshot {
        val b = batteryState(context)
        return DeviceStateSnapshot(
            thermal = thermalStatus(context),
            thermalHeadroom = DeviceStatus.thermalHeadroom(context),
            batteryPercent = b.percent,
            batteryTempC = b.tempC,
            plugged = b.plugged,
            timeMs = System.currentTimeMillis(),
        )
    }

    /** Stamp one probe outcome (success path) onto a record; shared by measured and FULL warmup runs. */
    private fun fillOutcomeRecord(
        record: RunRecord,
        outcome: ItemOutcome,
        batteryBefore: BatteryState,
        batteryAfter: BatteryState,
        headroomBefore: Double,
        headroomAfter: Double,
        wavName: String?,
    ) {
        record.apply {
            status = if (outcome.silent) RunStatus.SILENT else RunStatus.OK
            frames = outcome.frames
            audioDurationS = outcome.durationS
            sampleRate = outcome.sampleRate
            batteryBeforePct = batteryBefore.percent
            batteryAfterPct = batteryAfter.percent
            batteryTempBeforeC = batteryBefore.tempC
            batteryTempAfterC = batteryAfter.tempC
            pluggedBefore = batteryBefore.plugged
            pluggedAfter = batteryAfter.plugged
            thermalBefore = outcome.thermalBefore
            thermalAfter = outcome.thermalAfter
            thermalHeadroomBefore = headroomBefore
            thermalHeadroomAfter = headroomAfter
            cpuPercent = outcome.cpuPercent
            rms = outcome.rms
            peakAbs = outcome.peakAbs
            clipped = outcome.clipped
            wavFile = wavName
        }
        record.timings.apply {
            loadMs = currentLoadMs
            frontendMs = outcome.frontendMs
            prefillMs = outcome.prefillMs
            decodeMs = outcome.decodeMs
            vocoderMs = outcome.vocoderMs
            totalSynthMs = outcome.totalMs
            firstFrameMs = outcome.firstFrameMs
            firstChunkMs = outcome.firstChunkMs
        }
        record.memory.apply {
            pssBeforeMb = outcome.pssBeforeMb
            pssAfterMb = outcome.pssAfterMb
            vmHwmMb = outcome.vmHwmMb
            vmRssMb = outcome.vmRssMb
            nativePeakMb = outcome.nativePeakMb
            javaPeakMb = outcome.javaPeakMb
        }
    }

    private fun baseRecord(item: PlanItem, pack: PackInfo): RunRecord = RunRecord(
        packName = pack.name,
        packType = pack.type,
        precisionDir = pack.precisionDir,
        corpusId = item.corpusItem.id,
        text = item.corpusItem.text,
        language = item.corpusItem.language,
        speaker = item.corpusItem.speaker,
        threads = item.threads,
        repeatIndex = item.repeatIndex,
        warmup = item.warmup,
        params = GenerationParams(),
        mode = currentMode,
    )

    private fun failRemaining(items: List<PlanItem>, status: RunStatus, error: String) {
        for (item in items) {
            // QUICK warmups stay unrecorded; FULL records guard/load failures
            // for warmups too (MicMask raw runs), still excluding them from UI.
            if (item.warmup && suiteKind != SuiteKind.FULL) continue
            val pack = packsByName[item.packName]
            val battery = batteryState(context)
            val headroom = DeviceStatus.thermalHeadroom(context)
            val record = if (pack != null) {
                baseRecord(item, pack)
            } else {
                RunRecord(
                    packName = item.packName,
                    packType = "unknown",
                    precisionDir = "",
                    corpusId = item.corpusItem.id,
                    text = item.corpusItem.text,
                    language = item.corpusItem.language,
                    speaker = item.corpusItem.speaker,
                    threads = item.threads,
                    repeatIndex = item.repeatIndex,
                    warmup = item.warmup,
                    params = GenerationParams(),
                    mode = currentMode,
                )
            }
            record.apply {
                this.status = status
                this.error = error
                batteryBeforePct = battery.percent
                batteryAfterPct = battery.percent
                batteryTempBeforeC = battery.tempC
                batteryTempAfterC = battery.tempC
                pluggedBefore = battery.plugged
                pluggedAfter = battery.plugged
                thermalHeadroomBefore = headroom
                thermalHeadroomAfter = headroom
                timings.loadMs = currentLoadMs
            }
            records += record
            if (!item.warmup) {
                onItem(record)
                logLine(ReportWriter.resultLine(record))
            }
        }
    }

    private fun wavFileFor(item: PlanItem): File {
        if (singleMode) return singleWavFile!!
        val dir = File(outDir, "runs")
        val safePack = item.packName.replace(Regex("[^A-Za-z0-9._-]"), "_")
        return if (item.warmup) {
            File(dir, "warmup_${safePack}_${item.corpusItem.id}_th${item.threads}.wav")
        } else {
            File(dir, "${safePack}_${item.corpusItem.id}_th${item.threads}_r${item.repeatIndex}.wav")
        }
    }

    private fun finish() {
        releaseWakeLock()
        val done = onDone
        val runsCopy = ArrayList(records)
        val out = outDir
        if (singleMode || out == null) {
            active = false
            done(runsCopy, null)
            return
        }
        // Report + zip on a background thread; callback back on main.
        val device = deviceInfo(context, ortVersion)
        val headerPacks = plan.map { it.packName }.distinct().mapNotNull { packsByName[it] }
        val header = SuiteHeader(
            suiteKind = suiteKind.name,
            startedAtIso = startedAtIso,
            packs = headerPacks,
            notes = notes,
            finishedAtIso = isoNow(),
            stateStart = stateStart,
            stateEnd = deviceStateSnapshot(),
        )
        val logSnapshot = ArrayList(logLines)
        Thread({
            var zip: File? = null
            var writeError: String? = null
            try {
                out.mkdirs()
                File(out, "report.json").writeText(
                    ReportWriter.toJson(device, header, runsCopy), Charsets.UTF_8
                )
                File(out, "summary.md").writeText(
                    ReportWriter.toMarkdown(device, header, runsCopy), Charsets.UTF_8
                )
                File(out, "log.txt").writeText(logSnapshot.joinToString("\n"), Charsets.UTF_8)
                val deviceTxt = buildString {
                    appendLine("manufacturer=${device.manufacturer}")
                    appendLine("model=${device.model}")
                    appendLine("device=${device.device}")
                    appendLine("hardware=${device.hardware}")
                    appendLine("app=${device.app}")
                    appendLine("soc=${device.soc}")
                    appendLine("cpus=${device.cpus}")
                    appendLine("totalRamMb=${device.totalRamMb}")
                    appendLine("deviceTier=${device.deviceTier}")
                    appendLine("android=${device.androidRelease} sdk=${device.sdkInt}")
                    appendLine("abis=${device.abis.joinToString(",")}")
                    appendLine("ort=${device.ortVersion}")
                    appendLine("executionProvider=${header.executionProvider}")
                }
                File(out, "device.txt").writeText(deviceTxt, Charsets.UTF_8)
                zip = File(out.parentFile, out.name + ".zip")
                zipDirectory(out, zip)
            } catch (e: Exception) {
                writeError = e.stackTraceToString().take(500)
            }
            val zipFile = zip
            val err = writeError
            mainHandler.post {
                active = false
                if (err != null) logLine("report write FAILED: $err") else logLine("bundle written: ${zipFile?.absolutePath}")
                done(runsCopy, zipFile)
            }
        }, "report-write").start()
    }

    /** Load-phase failures keep their cause in the status (not flat FAIL). */
    private fun loadFailureStatus(e: Throwable): RunStatus = when (e) {
        is LoadError.Died -> RunStatus.CRASH
        is LoadError.Timeout -> RunStatus.TIMEOUT
        else -> RunStatus.FAIL
    }

    private fun describeLoadError(e: Throwable): String = when (e) {
        is LoadError.MessageError -> "${e.stage}: ${e.detailMessage.take(600)}"
        is LoadError.Died -> e.detail
        is LoadError.Timeout -> "load timeout"
        else -> e.toString().take(600)
    }

    private fun describeItemError(e: Throwable): Pair<RunStatus, String> {
        return when (e) {
            is ItemError.MessageError -> RunStatus.FAIL to "${e.stage}: ${e.detailMessage.take(800)}"
            is ItemError.Died -> RunStatus.CRASH to e.detail
            is ItemError.Timeout -> RunStatus.TIMEOUT to "item timeout"
            else -> RunStatus.FAIL to e.toString().take(800)
        }
    }

    private fun acquireWakeLock() {
        try {
            val pm = context.getSystemService(PowerManager::class.java)
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ttsbench:suite")
            // Untimed: released in finish(); a fixed timeout could lapse mid-FULL-scan.
            wakeLock?.acquire()
        } catch (e: Exception) {
            logLine("WakeLock acquire failed: $e")
        }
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

        fun batteryState(context: Context): BatteryState {
            return try {
                val intent = context.registerReceiver(
                    null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)
                )
                val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
                val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
                val plugged = intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
                val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
                BatteryState(
                    percent = if (level < 0 || scale <= 0) -1 else level * 100 / scale,
                    plugged = plugged != 0,
                    tempC = if (tempTenths == Int.MIN_VALUE) -1.0 else tempTenths / 10.0,
                )
            } catch (e: Exception) {
                BatteryState(-1, false)
            }
        }

        /** PowerManager thermal status (THERMAL_STATUS_SEVERE=3), API29+; -1 below. */
        fun thermalStatus(context: Context): Int = DeviceStatus.thermalStatus(context)

        fun deviceInfo(context: Context, ortVersion: String): DeviceInfo {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
            val mem = android.app.ActivityManager.MemoryInfo()
            am.getMemoryInfo(mem)
            val soc = if (Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL.isNotEmpty()) {
                Build.SOC_MODEL
            } else {
                listOf(Build.HARDWARE, Build.BOARD, Build.DEVICE).firstOrNull { it.isNotEmpty() } ?: "unknown"
            }
            val appLabel = runCatching {
                val ver = context.packageManager.getPackageInfo(context.packageName, 0).versionName
                if (ver.isNullOrEmpty()) context.packageName else "${context.packageName} $ver"
            }.getOrDefault(context.packageName)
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
                device = Build.DEVICE ?: "",
                hardware = Build.HARDWARE ?: "",
                app = appLabel,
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

