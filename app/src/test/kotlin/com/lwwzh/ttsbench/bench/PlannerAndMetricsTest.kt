package com.lwwzh.ttsbench.bench

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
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
        // 2 packs x 4 thread-configs x (1 warmup + 3 short + 2 long)
        assertEquals(2 * 4 * 6, plan.size)
        assertEquals(listOf(1, 2, 4, 8), plan.map { it.threads }.distinct().sorted())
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
