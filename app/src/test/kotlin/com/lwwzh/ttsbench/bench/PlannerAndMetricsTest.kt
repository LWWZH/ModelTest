package com.lwwzh.ttsbench.bench

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File

class PlannerAndMetricsTest {
    private val corpus = listOf(
        CorpusItem("zh-short", "Chinese", "Vivian", TextLength.SHORT, "你好"),
        CorpusItem("en-long", "English", "Ryan", TextLength.LONG, "hello world this is long"),
    )

    private fun pack(name: String, precision: String) = PackInfo(
        name = name,
        dir = File("/nonexistent/$name"),
        manifest = PackManifest(
            type = "qwen3-tts-customvoice-onnx", sourceRepo = "r", sourceRevision = "x",
            precisionDir = precision, license = "Apache-2.0", files = emptyList(),
        ),
        totalBytes = 0,
    )

    @Test fun quickUsesInt4PackAnd4Threads() {
        val packs = listOf(pack("p-fp16", "cpu_fp16"), pack("p-int4", "cpu_int4"))
        val plan = SuitePlanner.plan(packs, SuiteKind.QUICK, corpus)
        // Compressed protocol: 1 pack x 1 thread-config; ONE warmup (first
        // corpus item only) + short x3 repeats + long x2 repeats.
        assertEquals(6, plan.size)
        assertTrue(plan.all { it.packName == "p-int4" && it.threads == 4 })
        assertEquals(5, SuitePlanner.measuredCount(plan))
        assertTrue(plan.first().warmup && plan.first().repeatIndex == -1)
        assertEquals(1, plan.count { it.warmup })
        assertEquals(listOf(0, 1, 2), plan.filter { !it.warmup && it.corpusItem.id == "zh-short" }.map { it.repeatIndex })
        assertEquals(listOf(0, 1), plan.filter { !it.warmup && it.corpusItem.id == "en-long" }.map { it.repeatIndex })
    }

    @Test fun fullSweepsThreadsAndPacks() {
        val packs = listOf(pack("p-int4", "cpu_int4"), pack("p-fp16", "cpu_fp16"))
        val plan = SuitePlanner.plan(packs, SuiteKind.FULL, corpus)
        // MicMask-standard FULL: 2 packs x 4 thread-configs x per corpus
        // (1 warmup + 3 measured) - long texts get the full 3 repeats too.
        assertEquals(2 * 4 * 8, plan.size)
        assertEquals(2 * 4 * 6, SuitePlanner.measuredCount(plan))
        assertEquals(listOf(1, 2, 4, 8), plan.map { it.threads }.distinct().sorted())
    }

    @Test fun fullWarmupPrecedesEachCorpusItem() {
        val plan = SuitePlanner.plan(listOf(pack("p-int4", "cpu_int4")), SuiteKind.FULL, corpus)
        // First variant (threads=1): warmup+3 for zh-short, then warmup+3 for en-long.
        val firstVariant = plan.filter { it.threads == 1 }
        assertEquals(
            listOf(true, false, false, false, true, false, false, false),
            firstVariant.map { it.warmup },
        )
        assertEquals(
            listOf("zh-short", "zh-short", "zh-short", "zh-short", "en-long", "en-long", "en-long", "en-long"),
            firstVariant.map { it.corpusItem.id },
        )
        assertEquals(listOf(0, 1, 2), firstVariant.filter { !it.warmup && it.corpusItem.id == "en-long" }.map { it.repeatIndex })
        // repeatsFor is kind-split: FULL uniform 3, QUICK keeps short3/long2.
        assertEquals(3, SuitePlanner.repeatsFor(corpus[1], SuiteKind.FULL))
        assertEquals(2, SuitePlanner.repeatsFor(corpus[1], SuiteKind.QUICK))
        assertEquals(3, SuitePlanner.repeatsFor(corpus[0], SuiteKind.FULL))
    }

    @Test fun fullSingleThreadTierFromAppSelection() {
        val packs = listOf(pack("p-int4", "cpu_int4"), pack("p-fp16", "cpu_fp16"))
        val plan = SuitePlanner.plan(packs, SuiteKind.FULL, corpus, fullThreads = listOf(4))
        // 2 packs x 1 tier x per corpus (1 warmup + 3 measured)
        assertEquals(2 * 8, plan.size)
        assertEquals(2 * 6, SuitePlanner.measuredCount(plan))
        assertTrue(plan.all { it.threads == 4 })
        // Tier 6 (app-only choice, not in the default sweep) is accepted.
        val th6 = SuitePlanner.plan(listOf(pack("p-int4", "cpu_int4")), SuiteKind.FULL, corpus, fullThreads = listOf(6))
        assertTrue(th6.all { it.threads == 6 })
    }

    @Test fun fullEmptyThreadSelectionRejectedQuickIgnoresIt() {
        try {
            SuitePlanner.plan(listOf(pack("p-int4", "cpu_int4")), SuiteKind.FULL, corpus, fullThreads = emptyList())
            fail("FULL must reject an empty thread selection")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("threads"))
        }
        // QUICK ignores fullThreads entirely: still the frozen th4 headline plan.
        val quick = SuitePlanner.plan(listOf(pack("p-int4", "cpu_int4")), SuiteKind.QUICK, corpus, fullThreads = listOf(1))
        assertEquals(6, quick.size)
        assertTrue(quick.all { it.threads == 4 })
    }

    @Test fun quickRejectsM5Fp32PackFullIncludesIt() {
        val m5 = PackInfo(
            name = "m5-tts-50m-fp32",
            dir = File("/nonexistent/m5-tts-50m-fp32"),
            manifest = PackManifest(
                type = "m5-tts-50m-onnx", sourceRepo = "ASLP-lab/M5-TTS-50M-ONNX", sourceRevision = "x",
                precisionDir = "fp32", license = "Apache-2.0", files = emptyList(),
            ),
            totalBytes = 0,
        )
        // Headline stays Qwen-INT4-only: an FP32 M5 pack must never satisfy
        // QUICK, but FULL sweeps it like any other installed pack.
        try {
            SuitePlanner.plan(listOf(m5), SuiteKind.QUICK, corpus)
            fail("QUICK must require an INT4 pack")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("INT4"))
        }
        val full = SuitePlanner.plan(listOf(m5), SuiteKind.FULL, corpus)
        assertTrue(full.all { it.packName == "m5-tts-50m-fp32" })
        assertEquals(4 * 8, full.size)
    }

    @Test fun timeoutsByLength() {
        val short = PlanItem("p", 4, corpus[0], false, 0)
        val long = PlanItem("p", 4, corpus[1], false, 0)
        assertEquals(900_000L, SuitePlanner.timeoutMsFor(short))
        assertEquals(2_700_000L, SuitePlanner.timeoutMsFor(long))
    }

    @Test fun audioCheckMetrics() {
        val silence = FloatArray(100)
        assertTrue(AudioCheck.isSilent(silence))
        assertEquals(0.0, AudioCheck.rms(silence), 1e-12)
        // constant 0.5 -> rms 0.5, peak 0.5
        val half = FloatArray(10) { 0.5f }
        assertEquals(0.5, AudioCheck.rms(half), 1e-9)
        assertEquals(0.5, AudioCheck.peakAbs(half).toDouble(), 1e-9)
        val clipped = floatArrayOf(1.0f, 0.1f)
        assertTrue(AudioCheck.isClipped(clipped))
    }

    @Test fun wavHeaderLayout() {
        val h = WavIo.header(24000, 4)
        assertEquals("RIFF", String(h, 0, 4, Charsets.US_ASCII))
        assertTrue(
            24000 == ((h[24].toInt() and 0xFF) or ((h[25].toInt() and 0xFF) shl 8) or
                ((h[26].toInt() and 0xFF) shl 16) or ((h[27].toInt() and 0xFF) shl 24))
        )
        assertTrue(4 == ((h[40].toInt() and 0xFF) or ((h[41].toInt() and 0xFF) shl 8)))
    }

    @Test fun procStatusParsing() {
        val text = listOf(
            "Name:\tprobe",
            "VmRSS:\t  123456 kB",
            "VmHWM:\t  2345678 kB",
            "Threads:\t5",
        ).joinToString("\n")
        assertEquals(123456L, ProcStatus.parseKb(text, "VmRSS"))
        assertEquals(2345678 / 1024.0, ProcStatus.vmHwmMb(text), 1e-9)
        assertEquals(-1L, ProcStatus.parseKb(text, "VmPeak"))
    }

    @Test fun memAggregatorPeaksAndReset() {
        val agg = MemAggregator()
        agg.add(MemSample(10.0, 5.0))
        agg.add(MemSample(42.5, 3.0))
        agg.add(MemSample(7.0, 99.0))
        assertEquals(42.5, agg.nativePeakMb(), 1e-9)
        assertEquals(99.0, agg.javaPeakMb(), 1e-9)
        agg.reset()
        assertEquals(0.0, agg.nativePeakMb(), 1e-9)
        assertEquals(0, agg.sampleCount())
    }
}
