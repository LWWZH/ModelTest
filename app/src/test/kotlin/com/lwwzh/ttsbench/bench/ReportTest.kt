package com.lwwzh.ttsbench.bench

import com.lwwzh.ttsbench.tts.GenerationParams
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ReportTest {
    private fun record(
        threads: Int = 4,
        status: RunStatus = RunStatus.OK,
        corpusId: String = "zh-short",
        warmup: Boolean = false,
        totalSynthMs: Long = 4000,
    ) =
        RunRecord(
            packName = "qwen3cv-int4",
            packType = "qwen3-tts-customvoice-onnx",
            precisionDir = "cpu_int4",
            corpusId = corpusId,
            text = "你好世界",
            language = "Chinese",
            speaker = "Vivian",
            threads = threads,
            repeatIndex = if (warmup) -1 else 0,
            warmup = warmup,
            params = GenerationParams(),
            status = status,
        ).apply {
            frames = 100
            audioDurationS = 8.0
            timings.totalSynthMs = totalSynthMs
            timings.firstChunkMs = 900
            timings.firstFrameMs = 250
            timings.decodeMs = 2000
            timings.loadMs = 1200
            memory.vmHwmMb = 2048.0
        }

    private val device = DeviceInfo("testco", "Pixel Test", "Dimensity 9400+", 8, 16384, "15", 35, listOf("arm64-v8a"), "1.29.0")

    @Test fun jsonRoundTripsCoreFields() {
        val header = SuiteHeader("QUICK", "2026-12-26T10:00:00Z", emptyList(), notes = listOf("note1"))
        val json = JSONObject(ReportWriter.toJson(device, header, listOf(record())))
        assertEquals(2, json.getInt("schemaVersion"))
        assertEquals("Dimensity 9400+", json.getJSONObject("device").getString("soc"))
        val run = json.getJSONArray("runs").getJSONObject(0)
        assertEquals("OK", run.getString("status"))
        assertEquals(false, run.getBoolean("warmup"))
        assertEquals(true, run.getBoolean("isMedianRun"))
        assertEquals(0.5, run.getDouble("rtf"), 1e-9) // 4.0s synth / 8.0s audio
        assertEquals(900L, run.getLong("ttfaMs"))
        assertEquals(20.0, run.getDouble("msPerFrame"), 1e-9) // 2000ms decode / 100 frames
        assertEquals(900L, run.getJSONObject("timings").getLong("firstChunkMs"))
        assertEquals(0.9, run.getJSONObject("params").getDouble("temperature"), 1e-9)
        // variants[] aggregate (MicMask backends[] analogue)
        val variant = json.getJSONArray("variants").getJSONObject(0)
        assertEquals("qwen3cv-int4", variant.getString("packName"))
        assertEquals(4, variant.getInt("threads"))
        assertEquals(1200L, variant.getLong("loadMs"))
        assertEquals("fresh-process", variant.getString("peakReset"))
        assertEquals(2048.0, variant.getDouble("peakVmHwmMb"), 1e-9)
        val kase = variant.getJSONArray("cases").getJSONObject(0)
        assertEquals(4000.0, kase.getDouble("synthMs"), 1e-9)
        assertEquals(900.0, kase.getDouble("ttfaMs"), 1e-9)
        assertEquals(20.0, kase.getDouble("msPerFrame"), 1e-9)
        assertEquals(1, kase.getInt("okCount"))
        assertEquals(1, kase.getInt("plannedCount"))
        assertEquals(1, kase.getJSONArray("runs").length())
    }

    @Test fun ttfaFallbackChain() {
        val noChunk = record().apply { timings.firstChunkMs = -1 }
        assertEquals(250L, noChunk.ttfaMs) // falls back to first frame
        val noChunkNoFrame = record().apply { timings.firstChunkMs = -1; timings.firstFrameMs = -1 }
        assertEquals(4000L, noChunkNoFrame.ttfaMs) // falls back to whole synthesis
        val nothing = record().apply {
            timings.firstChunkMs = -1; timings.firstFrameMs = -1; timings.totalSynthMs = -1
        }
        assertEquals(-1L, nothing.ttfaMs)
        assertEquals(-1.0, record().apply { frames = 0 }.msPerFrame, 1e-9)
    }

    @Test fun warmupRecordedButExcludedFromMedians() {
        val warm = record(warmup = true, totalSynthMs = 99_000)
        val runs = listOf(
            warm,
            record(totalSynthMs = 3000),
            record(totalSynthMs = 4000),
            record(totalSynthMs = 5000),
        )
        val header = SuiteHeader("FULL", "2026-12-26T10:00:00Z", emptyList())
        val json = JSONObject(ReportWriter.toJson(device, header, runs))
        // Case median is over the 3 measured OK runs only (4000), warmup present raw.
        val kase = json.getJSONArray("variants").getJSONObject(0).getJSONArray("cases").getJSONObject(0)
        assertEquals(4000.0, kase.getDouble("synthMs"), 1e-9)
        assertEquals(3, kase.getInt("okCount"))
        assertEquals(3, kase.getInt("plannedCount"))
        assertEquals(1, kase.getInt("warmupCount"))
        assertEquals(4, kase.getJSONArray("runs").length())
        assertEquals(true, kase.getJSONArray("runs").getJSONObject(0).getBoolean("warmup"))
        // Median run flagged on the 4000ms measured run, not the warmup.
        assertEquals(false, warm.isMedianRun)
        assertEquals(1, runs.count { it.isMedianRun })
        assertEquals(4000L, runs.single { it.isMedianRun }.timings.totalSynthMs)
        // Markdown headline median also excludes the warmup (would be 4500 otherwise).
        val md = ReportWriter.toMarkdown(device, header, runs)
        assertTrue(md.contains("| zh-short | 4 | 4.000 |"))
    }

    @Test fun thermalMaxAndStateSnapshotsInJson() {
        val r1 = record().apply { thermalAfter = 1 }
        val r2 = record(threads = 2).apply { thermalAfter = 3 }
        val header = SuiteHeader(
            "FULL", "2026-12-26T10:00:00Z", emptyList(),
            finishedAtIso = "2026-12-26T11:00:00Z",
            stateStart = DeviceStateSnapshot(thermal = 0, batteryPercent = 80, batteryTempC = 31.5, plugged = true, timeMs = 1),
            stateEnd = DeviceStateSnapshot(thermal = 2, batteryPercent = 78, batteryTempC = 33.0, plugged = true, timeMs = 2),
        )
        val json = JSONObject(ReportWriter.toJson(device, header, listOf(r1, r2)))
        assertEquals(3, json.getInt("thermalMax"))
        assertEquals("2026-12-26T11:00:00Z", json.getString("finishedAt"))
        assertTrue(json.getString("protocol").contains("warmup"))
        assertEquals(80, json.getJSONObject("stateStart").getInt("batteryPercent"))
        assertEquals(31.5, json.getJSONObject("stateStart").getDouble("batteryTempC"), 1e-9)
        assertEquals(2, json.getJSONObject("stateEnd").getInt("thermal"))
    }

    @Test fun variantPeakAgreesBetweenJsonAndMarkdownForSilent() {
        // SILENT runs carry real memory values (success path) but status != OK;
        // the variant peak must include them in BOTH variants[] and summary.md.
        val silent = record().apply { status = RunStatus.SILENT; memory.vmHwmMb = 4096.0 }
        val ok = record()
        val header = SuiteHeader("FULL", "2026-12-26T10:00:00Z", emptyList())
        val json = JSONObject(ReportWriter.toJson(device, header, listOf(ok, silent)))
        assertEquals(4096.0, json.getJSONArray("variants").getJSONObject(0).getDouble("peakVmHwmMb"), 1e-9)
        val md = ReportWriter.toMarkdown(device, header, listOf(ok, silent))
        // Memory-detail row (OK medians) shows the variant peak 4096, while the
        // headline VmHWM median stays over OK runs only (2048) - the detail row
        // is the one containing the load/frame/stage columns.
        assertTrue(md.contains("| 4096 |"))
        assertTrue(md.contains("| zh-short | 4 | 4.000 | 0.500 | 900 | 250 | 20.00 | 2048 | 8.00 |"))
    }

    @Test fun markdownHasHeadlineAndAppendix() {
        val header = SuiteHeader("FULL", "2026-12-26T10:00:00Z", emptyList())
        val md = ReportWriter.toMarkdown(device, header, listOf(record(4), record(2)))
        assertTrue(md.contains("Headline"))
        assertTrue(md.contains("全扫描附录"))
        assertTrue(md.contains("| zh-short | 4 | 4.000 | 0.500 | 900 | 250 | 20.00 | 2048 | 8.00 |"))
    }

    @Test fun markdownListsFailures() {
        val header = SuiteHeader("QUICK", "t", emptyList())
        val bad = record().apply { status = RunStatus.CRASH; error = "native crash" }
        val md = ReportWriter.toMarkdown(device, header, listOf(bad))
        assertTrue(md.contains("CRASH"))
        assertTrue(md.contains("native crash"))
    }

    @Test fun markdownTagsWarmupFailures() {
        val header = SuiteHeader("FULL", "t", emptyList())
        val badWarm = record(warmup = true).apply { status = RunStatus.TIMEOUT; error = "warmup timeout" }
        val md = ReportWriter.toMarkdown(device, header, listOf(badWarm, record()))
        assertTrue(md.contains("(warmup)"))
        assertTrue(md.contains("warmup timeout"))
    }

    @Test fun resultLineFormat() {
        val line = ReportWriter.resultLine(record())
        assertEquals(
            "RESULT|qwen3-tts-customvoice-onnx|cpu_int4|zh-short|th4|OK|totalMs=4000|loadMs=1200|ttfaMs=900|rtf=0.500|vmHwmMb=2048.000",
            line,
        )
    }

    @Test fun medianOddEven() {
        assertEquals(2.0, ReportWriter.median(listOf(3.0, 1.0, 2.0)), 1e-9)
        assertEquals(2.5, ReportWriter.median(listOf(1.0, 2.0, 3.0, 4.0)), 1e-9)
        assertEquals(-1.0, ReportWriter.median(emptyList()), 1e-9)
    }

    @Test fun corpusParses() {
        val items = Corpus.parse(
            """{"items":[{"id":"zh-short","language":"Chinese","speaker":"Vivian","length":"short","text":"你好"}]}"""
        )
        assertEquals(1, items.size)
        assertEquals("Vivian", items[0].speaker)
    }

    @Test fun manifestVerifyDetectsTamper() {
        val dir = File.createTempFile("pack", "").apply { delete(); mkdirs() }
        try {
            val f = File(dir, "a.onnx")
            f.writeBytes(byteArrayOf(1, 2, 3, 4))
            val manifest = PackManifest(
                type = "t", sourceRepo = "r", sourceRevision = "abc",
                precisionDir = "cpu_int4", license = "Apache-2.0",
                files = listOf(PackFile("a.onnx", 4L, PackInfo.sha256Hex(f))),
            )
            File(dir, "manifest.json").writeText(manifest.toJson().toString())
            val info = PackStore.scan(dir.parentFile).first { it.name == dir.name }
            assertEquals(manifest.type, info.manifest?.type)
            assertTrue("expected ok, got ${info.verify()}", info.verify().ok)
            f.writeBytes(byteArrayOf(1, 2, 3, 5))
            val after = info.verify()
            assertTrue(!after.ok && after.mismatched == listOf("a.onnx"))
        } finally {
            dir.deleteRecursively()
        }
    }
}
