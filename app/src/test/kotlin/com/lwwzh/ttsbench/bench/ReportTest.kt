package com.lwwzh.ttsbench.bench

import com.lwwzh.ttsbench.tts.GenerationParams
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ReportTest {
    private fun record(threads: Int = 4, status: RunStatus = RunStatus.OK, corpusId: String = "zh-short") =
        RunRecord(
            packName = "qwen3cv-int4",
            packType = "qwen3-tts-customvoice-onnx",
            precisionDir = "cpu_int4",
            corpusId = corpusId,
            text = "你好世界",
            language = "Chinese",
            speaker = "Vivian",
            threads = threads,
            repeatIndex = 0,
            params = GenerationParams(),
            status = status,
        ).apply {
            frames = 100
            audioDurationS = 8.0
            timings.totalSynthMs = 4000
            timings.firstChunkMs = 900
            timings.firstFrameMs = 250
            timings.loadMs = 1200
            memory.vmHwmMb = 2048.0
        }

    private val device = DeviceInfo("testco", "Pixel Test", "Dimensity 9400+", 8, 16384, "15", 35, listOf("arm64-v8a"), "1.29.0")

    @Test fun jsonRoundTripsCoreFields() {
        val header = SuiteHeader("QUICK", "2026-12-26T10:00:00Z", emptyList(), notes = listOf("note1"))
        val json = JSONObject(ReportWriter.toJson(device, header, listOf(record())))
        assertEquals(1, json.getInt("schemaVersion"))
        assertEquals("Dimensity 9400+", json.getJSONObject("device").getString("soc"))
        val run = json.getJSONArray("runs").getJSONObject(0)
        assertEquals("OK", run.getString("status"))
        assertEquals(0.5, run.getDouble("rtf"), 1e-9) // 4.0s synth / 8.0s audio
        assertEquals(900L, run.getJSONObject("timings").getLong("firstChunkMs"))
        assertEquals(0.9, run.getJSONObject("params").getDouble("temperature"), 1e-9)
    }

    @Test fun markdownHasHeadlineAndAppendix() {
        val header = SuiteHeader("FULL", "2026-12-26T10:00:00Z", emptyList())
        val md = ReportWriter.toMarkdown(device, header, listOf(record(4), record(2)))
        assertTrue(md.contains("Headline"))
        assertTrue(md.contains("全扫描附录"))
        assertTrue(md.contains("| zh-short | 4 | 4.000 | 0.500 | 900 | 250 | 2048 | 8.00 |"))
    }

    @Test fun markdownListsFailures() {
        val header = SuiteHeader("QUICK", "t", emptyList())
        val bad = record().apply { status = RunStatus.CRASH; error = "native crash" }
        val md = ReportWriter.toMarkdown(device, header, listOf(bad))
        assertTrue(md.contains("CRASH"))
        assertTrue(md.contains("native crash"))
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
