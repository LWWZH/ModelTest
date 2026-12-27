package com.lwwzh.ttsbench.ui

import android.app.AlertDialog
import androidx.activity.ComponentActivity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import android.os.StatFs
import android.text.method.ScrollingMovementMethod
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.core.content.FileProvider
import androidx.documentfile.provider.DocumentFile
import com.lwwzh.ttsbench.bench.Corpus
import com.lwwzh.ttsbench.bench.CorpusItem
import com.lwwzh.ttsbench.bench.PackInfo
import com.lwwzh.ttsbench.bench.PackStore
import com.lwwzh.ttsbench.bench.PlanItem
import com.lwwzh.ttsbench.bench.ReportWriter
import com.lwwzh.ttsbench.bench.RunRecord
import com.lwwzh.ttsbench.bench.RunStatus
import com.lwwzh.ttsbench.bench.TextLength
import com.lwwzh.ttsbench.bench.Storage
import com.lwwzh.ttsbench.bench.SuiteKind
import com.lwwzh.ttsbench.bench.SuitePlanner
import com.lwwzh.ttsbench.bench.SuiteRequest
import com.lwwzh.ttsbench.bench.SuiteRunner
import com.lwwzh.ttsbench.probe.ProbeClient
import com.lwwzh.ttsbench.tts.M5Adapter
import com.lwwzh.ttsbench.tts.Qwen3Adapter
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Bench console: pack status -> suite config -> run -> live log -> results. */
class MainActivity : ComponentActivity() {
    private lateinit var packStatusTv: TextView
    private lateinit var storageTv: TextView
    private lateinit var planInfoTv: TextView
    private lateinit var corpusTv: TextView
    private lateinit var logTv: TextView
    private lateinit var resultsTv: TextView
    private lateinit var suiteSpinner: Spinner
    private lateinit var suiteThreadsSpinner: Spinner
    private lateinit var packSpinner: Spinner
    private lateinit var speakerSpinner: Spinner
    private lateinit var langSpinner: Spinner
    private lateinit var threadsSpinner: Spinner
    private lateinit var freeTextEt: EditText
    private lateinit var runSuiteBtn: Button
    private lateinit var runSingleBtn: Button
    private lateinit var stopBtn: Button

    private var packs: List<PackInfo> = emptyList()
    private var corpus: List<CorpusItem> = emptyList()
    private var client: ProbeClient? = null
    private var runner: SuiteRunner? = null
    private var running = false
    private var mediaPlayer: MediaPlayer? = null
    private var lastZip: File? = null
    private var lastWav: File? = null
    private val doneRecords = ArrayList<RunRecord>()
    private val destructiveButtons = ArrayList<Button>()

    private fun filesRoot(): File = getExternalFilesDir(null) ?: filesDir
    private val packsRoot: File get() = File(filesRoot(), "packs")
    private val resultsRoot: File get() = File(filesRoot(), "results")

    private val importLauncher = registerForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.OpenDocumentTree()
    ) { uri: Uri? ->
        if (uri != null) {
            appendLog("importing pack from $uri ...")
            Thread { importPack(uri) }.start()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        corpus = try {
            Corpus.loadFromAssets({ assets.open(it) })
        } catch (e: Exception) {
            appendLog("corpus load failed: $e")
            emptyList()
        }
        client = ProbeClient(this) { line -> runOnUiThread { appendLog(line) } }
        buildUi()
        refreshPacks()
        refreshStorage()
        corpusTv.text = corpus.joinToString("\n") {
            "• ${it.id} [${it.language}/${it.speaker}] ${it.text.take(28)}…"
        }
        updatePlanInfo()
    }

    override fun onDestroy() {
        try { runner?.stopped = true } catch (e: Exception) { }
        try { client?.release() } catch (e: Exception) { }
        try { mediaPlayer?.release() } catch (e: Exception) { }
        super.onDestroy()
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
        }
        fun tv(text: String = "", size: Float = 14f, bold: Boolean = false): TextView =
            TextView(this).apply {
                this.text = text
                textSize = size
                if (bold) setTypeface(typeface, Typeface.BOLD)
                setPadding(0, 6, 0, 6)
            }
        fun btn(text: String, onClick: () -> Unit): Button =
            Button(this).apply {
                this.text = text
                setOnClickListener { onClick() }
            }
        fun row(vararg views: View): LinearLayout =
            LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                views.forEach { addView(it, LinearLayout.LayoutParams(0, -2, 1f)) }
            }
        fun spinner(items: List<String>): Spinner =
            Spinner(this).apply {
                adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, items)
            }

        root.addView(tv("TTS Bench", 22f, true))
        root.addView(tv("Model packs（用 tools/push_pack.ps1 推包到 app 内部 files/packs/，勿直接 adb push 到外部目录；或 SAF 导入）", 13f, true))
        packStatusTv = tv("…")
        root.addView(packStatusTv)
        val refreshBtn = btn("刷新 packs") { refreshPacks() }
        val importBtn = btn("SAF 导入 pack") { importLauncher.launch(null) }
        destructiveButtons += refreshBtn
        destructiveButtons += importBtn
        root.addView(row(refreshBtn, importBtn))

        root.addView(tv("Suite", 13f, true))
        suiteSpinner = spinner(listOf("QUICK", "FULL"))
        suiteThreadsSpinner = spinner(
            listOf("全部 {1,2,4,8}") + SuitePlanner.THREAD_CHOICES.map { it.toString() }
        ).apply { isEnabled = false }
        suiteSpinner.onItemSelectedListener = simpleSelected {
            suiteThreadsSpinner.isEnabled = selectedSuiteKind() == SuiteKind.FULL
            updatePlanInfo()
        }
        suiteThreadsSpinner.onItemSelectedListener = simpleSelected { updatePlanInfo() }
        packSpinner = spinner(emptyList())
        root.addView(row(suiteSpinner, suiteThreadsSpinner))
        planInfoTv = tv()
        root.addView(planInfoTv)
        runSuiteBtn = btn("运行 Suite") { startSuite() }
        stopBtn = btn("停止") {
            runner?.stopped = true
            appendLog("stop requested (current item will finish/abort at next checkpoint)")
        }.apply { isEnabled = false }
        root.addView(row(runSuiteBtn, stopBtn))

        root.addView(tv("语料（固定 4 条）", 13f, true))
        corpusTv = tv()
        root.addView(corpusTv)

        root.addView(tv("单次运行（自由文本）", 13f, true))
        freeTextEt = EditText(this).apply {
            hint = "输入要合成的文本…"
            minLines = 2
        }
        root.addView(freeTextEt)
        root.addView(row(tv("pack（单次/删除用）", 12f), packSpinner))
        speakerSpinner = spinner(Qwen3Adapter.DEFAULT_SPEAKERS)
        langSpinner = spinner(Qwen3Adapter.DEFAULT_LANGUAGES)
        threadsSpinner = spinner(SuitePlanner.THREAD_CHOICES.map { it.toString() }).apply { setSelection(2) }
        root.addView(row(speakerSpinner, langSpinner, threadsSpinner))
        runSingleBtn = btn("单次生成并播放") { startSingle() }
        root.addView(runSingleBtn)

        root.addView(tv("结果操作", 13f, true))
        root.addView(row(
            btn("播放上次") { playLast() },
            btn("分享 zip") { shareLast() },
            btn("复制 MD") { copyMarkdown() },
        ))
        storageTv = tv()
        root.addView(storageTv)
        val cleanupAllBtn = btn("清理全部结果") { confirmCleanupResults() }
        val deletePackBtn = btn("删除选中 pack") { confirmDeleteSelectedPack() }
        val deleteLastBtn = btn("删除上次套件") { confirmDeleteLastSuite() }
        destructiveButtons += cleanupAllBtn
        destructiveButtons += deletePackBtn
        destructiveButtons += deleteLastBtn
        root.addView(row(cleanupAllBtn, deletePackBtn, deleteLastBtn))

        root.addView(tv("实时日志", 13f, true))
        logTv = tv("", 11f).apply {
            typeface = Typeface.MONOSPACE
            movementMethod = ScrollingMovementMethod()
            setTextColor(Color.DKGRAY)
        }
        val logScroll = ScrollView(this).apply {
            addView(logTv)
            layoutParams = LinearLayout.LayoutParams(-1, 520)
        }
        root.addView(logScroll)

        root.addView(tv("最近运行", 13f, true))
        resultsTv = tv()
        root.addView(resultsTv)

        val scroll = ScrollView(this).apply { addView(root) }
        setContentView(scroll)
    }

    private fun simpleSelected(cb: () -> Unit) = object : android.widget.AdapterView.OnItemSelectedListener {
        override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, pos: Int, id: Long) = cb()
        override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
    }

    private fun refreshPacks() {
        packsRoot.mkdirs()
        packs = PackStore.scanAll(listOf(packsRoot, File(filesDir, "packs")))
        packStatusTv.text = if (packs.isEmpty()) {
            "（无 pack）用 tools/push_pack.ps1 推包（经 /data/local/tmp + run-as 复制到内部 files/packs/），然后点刷新"
        } else {
            packs.joinToString("\n") { p ->
                val m = p.manifest
                "• ${p.name} [${p.precisionDir}] ${Storage.humanBytes(p.totalBytes)}" +
                    when {
                        p.manifestError != null -> "  ⚠ manifest 解析失败: ${p.manifestError}"
                        m == null -> "  ⚠ manifest 缺失"
                        else -> "  ${m.type}"
                    }
            }
        }
        val names = packs.map { it.name }
        packSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, names)
        updateSpinnersFromPack(packs.firstOrNull())
        updatePlanInfo()
    }

    private fun refreshStorage() {
        val base = filesRoot()
        val packBytes = packs.sumOf { it.totalBytes }
        val resBytes = if (resultsRoot.exists()) Storage.dirSize(resultsRoot) else 0
        val free = try {
            StatFs(base.absolutePath).availableBytes
        } catch (e: Exception) { -1L }
        storageTv.text = "存储占用：packs ${Storage.humanBytes(packBytes)}，results ${Storage.humanBytes(resBytes)}" +
            if (free >= 0) "，剩余 ${Storage.humanBytes(free)}" else ""
    }

    /**
     * Repopulate the single-run speaker/language spinners from the pack's own
     * config (adapter capabilities), preserving the current selection when the
     * same id exists (case-insensitive: config keys are lowercase). Falls back
     * to the curated Qwen defaults when the pack config is unreadable.
     */
    private fun updateSpinnersFromPack(pack: PackInfo?) {
        if (pack == null || !::speakerSpinner.isInitialized) return
        try {
            val caps = when (pack.type) {
                M5Adapter.TYPE -> M5Adapter.capabilitiesFor(pack.dir)
                else -> Qwen3Adapter.capabilitiesFor(pack.dir)
            }
            fun reselect(sp: Spinner, items: List<String>) {
                if (items.isEmpty()) return
                val cur = sp.selectedItem as? String
                sp.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, items)
                val idx = items.indexOfFirst { it.equals(cur, ignoreCase = true) }
                if (idx >= 0) sp.setSelection(idx)
            }
            reselect(speakerSpinner, caps.speakers)
            val languages = caps.languages +
                if (caps.languages.any { it.equals("auto", true) }) emptyList() else listOf("Auto")
            reselect(langSpinner, languages)
        } catch (e: Exception) {
            // Keep the curated defaults already in the spinners.
        }
    }

    private fun selectedPack(): PackInfo? {
        val name = packSpinner.selectedItem as? String ?: return packs.firstOrNull()
        return packs.firstOrNull { it.name == name }
    }

    private fun selectedSuiteKind(): SuiteKind =
        if ((suiteSpinner.selectedItem as? String) == "FULL") SuiteKind.FULL else SuiteKind.QUICK

    /** FULL thread tiers from the suite spinner: 全部 = the full sweep, otherwise the single chosen tier. */
    private fun selectedFullThreads(): List<Int> {
        if (!::suiteThreadsSpinner.isInitialized) return SuitePlanner.FULL_THREADS
        val item = suiteThreadsSpinner.selectedItem as? String ?: return SuitePlanner.FULL_THREADS
        return item.toIntOrNull()?.let { listOf(it) } ?: SuitePlanner.FULL_THREADS
    }

    private fun updatePlanInfo() {
        if (!::planInfoTv.isInitialized) return
        val kind = selectedSuiteKind()
        planInfoTv.text = try {
            if (packs.isEmpty() || corpus.isEmpty()) {
                "（等待 packs/语料）"
            } else {
                val plan = SuitePlanner.plan(packs, kind, corpus, selectedFullThreads())
                val measured = SuitePlanner.measuredCount(plan)
                if (kind == SuiteKind.FULL) {
                    val tiers = plan.map { it.threads }.distinct().sorted()
                    val threadLabel = if (tiers.size == 1) "threads=${tiers.first()}" else "${tiers.size} 线程档（全部）"
                    "计划：${plan.size} 次执行（其中测量 $measured = ${corpus.size} 文本×${SuitePlanner.FULL_REPEATS}，每文本含1次warmup" +
                        " × ${packs.size} 包 × $threadLabel，MicMask 标准口径）"
                } else {
                    val prec = packs.firstOrNull { it.name == plan.firstOrNull()?.packName }?.precisionDir ?: "?"
                    "计划：${plan.size} 次执行（其中测量 $measured = ${corpus.size} 文本，短文本×${SuitePlanner.REPEATS_SHORT}/长文本×${SuitePlanner.REPEATS_LONG}，含1次warmup/变体，$prec 包，4 线程）"
                }
            }
        } catch (e: Exception) {
            "计划不可用：${e.message}"
        }
    }

    private fun storagePrecheck(extraBytes: Long): Boolean {
        return try {
            val free = StatFs(filesRoot().absolutePath).availableBytes
            free > extraBytes + 1_000_000_000L
        } catch (e: Exception) {
            true
        }
    }

    private fun startSuite() {
        if (running) return
        if (packs.isEmpty()) {
            appendLog("没有可用 pack，先 push_pack 或 SAF 导入")
            return
        }
        val kind = selectedSuiteKind()
        val plan = try {
            SuitePlanner.plan(packs, kind, corpus, selectedFullThreads())
        } catch (e: Exception) {
            appendLog("plan failed: $e")
            return
        }
        val packBytes = packs.sumOf { it.totalBytes }
        if (!storagePrecheck(packBytes / 4)) {
            AlertDialog.Builder(this)
                .setTitle("存储空间不足")
                .setMessage("剩余空间可能不足以容纳结果与模型包，仍要继续吗？")
                .setPositiveButton("继续") { _, _ -> launchSuite(kind, plan) }
                .setNegativeButton("取消", null)
                .show()
            return
        }
        launchSuite(kind, plan)
    }

    private fun newRunner(): SuiteRunner {
        val r = SuiteRunner(this, client!!) { line -> runOnUiThread { appendLog(line) } }
        runner = r
        return r
    }

    private fun launchSuite(kind: SuiteKind, plan: List<PlanItem>) {
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val outDir = File(resultsRoot, "${stamp}_${kind.name.lowercase(Locale.US)}")
        outDir.mkdirs()
        beginRun()
        val r = newRunner()
        appendLog("suite outDir=${outDir.absolutePath}")
        r.run(
            SuiteRequest(
            plan = plan,
            packsByName = packs.associateBy { it.name },
            outDir = outDir,
            suiteKind = kind,
            notes = listOf(
                "headline = threads=4 生产形态配置的中位数；扫描矩阵为附录",
                "ORT session: ALL_OPT + intra=调参扫描, inter 不设（镜像 MicMask 生产 TTS）",
                "生成参数为上游默认（seed=0），逐 run 记录于 report.json",
                "内存: PSS 前后差 + VmHWM/VmRSS（probe 进程）+ 100ms 堆采样峰值",
            ) + if (kind == SuiteKind.FULL) {
                listOf(
                    "FULL 线程档（app 内选择）: threads=${plan.map { it.threads }.distinct().sorted().joinToString(",")}（全部={1,2,4,8}）",
                    "FULL 协议对齐 MicMask TtsBench (feat/tts): 每语料 1 次 warmup（记录于 report.json runs[].warmup，汇总中位数不计）+ 3 次测量取中位数；variants[] 为按 (pack,threads) 的后端式汇总（冷加载 loadMs / 逐语料中位数 / 峰值 VmHWM / msPerFrame）；逐项记录 thermal headroom 与电池温度",
                    "与 MicMask 的已知偏差（有意保留）: seed 用上游默认 0 而非 MicMask 锁定的 1895；插电运行（MicMask 指南为拔电 ≥50%）；FULL 保留 packs×{1,2,4,8} 全扫描（MicMask 为单线程档重跑）；失败保留逐项状态 + OK 中位数（MicMask 为整语料失败即无中位数）",
                )
            } else {
                emptyList()
            } + if (packs.any { it.type == M5Adapter.TYPE }) {
                listOf(
                    "M5 pack: FP32 only (FULL appendix, never headline); sampling topk/temperature " +
                        "baked into depth_frame.onnx - adapter honors seed + 500-frame cap, other " +
                        "params recorded but ignored; voice is a pack-bundled reference clone"
                )
            } else {
                emptyList()
            },
            onProgress = { label, frames -> runOnUiThread { appendLog("  … $label: $frames frames") } },
            onItem = { rec -> runOnUiThread { showRecord(rec) } },
            onDone = { runs, zip ->
                runOnUiThread {
                    lastZip = zip
                    endRun()
                    appendLog("suite done: ${runs.count { !it.warmup }} measured runs (+${runs.count { it.warmup }} warmup recorded), zip=${zip?.absolutePath}")
                    if (zip != null) {
                        val wav = File(outDir, "runs").listFiles()?.firstOrNull { it.name.endsWith(".wav") }
                        if (wav != null) lastWav = wav
                    }
                    refreshStorage()
                    refreshResultsList()
                }
            },
            ),
        )
    }

    private fun startSingle() {
        if (running) return
        val pack = selectedPack()
        if (pack == null) {
            appendLog("没有可用 pack")
            return
        }
        val text = freeTextEt.text.toString().trim()
        if (text.isEmpty()) {
            appendLog("请输入文本")
            return
        }
        val threads = (threadsSpinner.selectedItem as? String ?: "4").toInt()
        val item = CorpusItem(
            id = "free",
            language = langSpinner.selectedItem as? String ?: "Auto",
            speaker = speakerSpinner.selectedItem as? String ?: "Vivian",
            length = if (text.length > 60) TextLength.LONG else TextLength.SHORT,
            text = text,
        )
        resultsRoot.mkdirs()
        val wav = File(resultsRoot, "single_${System.currentTimeMillis()}.wav")
        doneRecords.clear()
        beginRun()
        val r = newRunner()
        appendLog("single run pack=${pack.name} threads=$threads speaker=${item.speaker} lang=${item.language} (exploratory, not a measured suite run)")
        r.run(
            SuiteRequest(
            plan = listOf(PlanItem(pack.name, threads, item, warmup = false, repeatIndex = 0)),
            packsByName = mapOf(pack.name to pack),
            outDir = null,
            singleWav = wav,
            suiteKind = SuiteKind.SINGLE,
            onItem = { rec -> runOnUiThread { showRecord(rec) } },
            onDone = { runs, _ ->
                runOnUiThread {
                    endRun()
                    val rec = runs.firstOrNull()
                    if (rec != null && rec.status == RunStatus.OK) {
                        lastWav = wav
                        playFile(wav)
                    } else if (rec != null) {
                        appendLog("single run status=${rec.status} ${rec.error ?: ""}")
                    }
                }
            },
            ),
        )
    }

    private fun beginRun() {
        running = true
        doneRecords.clear()
        runSuiteBtn.isEnabled = false
        runSingleBtn.isEnabled = false
        stopBtn.isEnabled = true
        destructiveButtons.forEach { it.isEnabled = false }
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun endRun() {
        running = false
        runSuiteBtn.isEnabled = true
        runSingleBtn.isEnabled = true
        stopBtn.isEnabled = false
        destructiveButtons.forEach { it.isEnabled = true }
        window.clearFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun showRecord(rec: RunRecord) {
        doneRecords += rec
        // RESULT| line is already logged by SuiteRunner; don't duplicate it here.
        refreshResultsList()
    }

    private fun refreshResultsList() {
        if (doneRecords.isEmpty()) return
        resultsTv.text = doneRecords.takeLast(20).joinToString("\n") { r ->
            "${r.corpusId} th${r.threads} #${r.repeatIndex} ${r.status} " +
                "total=${r.timings.totalSynthMs}ms rtf=${"%.3f".format(r.rtf)} ttfa=${r.timings.firstChunkMs}ms"
        }
    }

    private fun playLast() {
        val f = lastWav
        if (f == null || !f.isFile) {
            appendLog("没有可播放的 wav（先跑一次生成）")
            return
        }
        playFile(f)
    }

    private fun playFile(f: File) {
        try {
            mediaPlayer?.release()
            mediaPlayer = MediaPlayer().apply {
                setDataSource(f.absolutePath)
                prepare()
                start()
            }
            appendLog("playing ${f.name}")
        } catch (e: Exception) {
            appendLog("play failed: $e")
        }
    }

    private fun shareLast() {
        val target = lastZip ?: lastWav
        if (target == null || !target.isFile) {
            appendLog("没有可分享的文件（先跑 suite 生成 zip）")
            return
        }
        try {
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", target)
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = if (target.extension == "zip") "application/zip" else "audio/wav"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(intent, "分享 ${target.name}"))
        } catch (e: Exception) {
            appendLog("share failed: $e")
        }
    }

    private fun copyMarkdown() {
        val zip = lastZip
        val dir = zip?.let { File(it.path.removeSuffix(".zip")) }
        val md = dir?.let { File(it, "summary.md") }
        val text = if (md != null && md.isFile) md.readText() else null
        if (text.isNullOrEmpty()) {
            appendLog("没有可复制的 summary.md（先跑 suite）")
            return
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("ttsbench summary", text))
        appendLog("summary.md 已复制到剪贴板")
    }

    private fun confirmDialog(title: String, message: String, action: () -> Unit) {
        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(message)
            .setPositiveButton("删除") { _, _ -> action() }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun confirmDeleteLastSuite() {
        val zip = lastZip
        if (zip == null || !zip.isFile) {
            appendLog("没有上次套件可删（先跑 suite）")
            return
        }
        val dir = File(zip.path.removeSuffix(".zip"))
        confirmDialog("删除上次套件结果", "删除 ${dir.name} 目录与 ${zip.name}？") {
            val okDir = dir.deleteRecursively()
            val okZip = zip.delete()
            appendLog("删除上次套件: dir=$okDir zip=$okZip")
            lastZip = null
            lastWav = null
            refreshStorage()
        }
    }

    private fun confirmCleanupResults() {
        confirmDialog("清理全部结果", "删除 results/ 下全部运行结果与 zip？（模型包不受影响）") {
            val n = deleteChildren(resultsRoot)
            appendLog("已清理 results：删除 $n 项")
            lastZip = null; lastWav = null
            refreshStorage()
        }
    }

    private fun confirmDeleteSelectedPack() {
        val pack = selectedPack()
        if (pack == null) {
            appendLog("没有选中 pack")
            return
        }
        confirmDialog("删除模型包", "删除 pack「${pack.name}」（${Storage.humanBytes(pack.totalBytes)}）？此操作不可恢复。") {
            val ok = pack.dir.deleteRecursively()
            appendLog("删除 pack ${pack.name}: $ok")
            refreshPacks()
            refreshStorage()
        }
    }

    private fun deleteChildren(dir: File): Int {
        if (!dir.exists()) return 0
        var n = 0
        dir.listFiles()?.forEach { child ->
            if (child.deleteRecursively()) n++
        }
        return n
    }

    private fun importPack(treeUri: Uri) {
        try {
            val root = DocumentFile.fromTreeUri(this, treeUri) ?: error("cannot open tree")
            val name = (root.name ?: "imported-pack").replace(Regex("[^A-Za-z0-9._-]"), "_")
            val dest = File(packsRoot, name)
            dest.mkdirs()
            copyTree(root, dest)
            runOnUiThread {
                appendLog("import done -> ${dest.absolutePath}")
                refreshPacks()
                refreshStorage()
            }
        } catch (e: Exception) {
            runOnUiThread { appendLog("import failed: $e") }
        }
    }

    private fun copyTree(src: DocumentFile, destDir: File) {
        for (child in src.listFiles()) {
            val name = child.name ?: continue
            if (child.isDirectory) {
                val sub = File(destDir, name)
                sub.mkdirs()
                copyTree(child, sub)
            } else {
                val out = File(destDir, name)
                contentResolver.openInputStream(child.uri)?.use { input ->
                    out.outputStream().use { output -> input.copyTo(output) }
                } ?: error("cannot open ${child.uri}")
            }
        }
    }

    private fun appendLog(line: String) {
        android.util.Log.i("ttsbench", line)
        if (!::logTv.isInitialized) return
        val sb = StringBuilder(logTv.text)
        if (sb.isNotEmpty()) sb.append("\n")
        sb.append(line)
        // keep only trailing ~400 lines in view
        val text = sb.toString()
        val lines = text.split("\n")
        logTv.text = if (lines.size > 400) lines.takeLast(400).joinToString("\n") else text
        logTv.post { (logTv.parent as? ScrollView)?.fullScroll(View.FOCUS_DOWN) }
    }
}
