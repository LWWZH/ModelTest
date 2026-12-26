package com.lwwzh.ttsbench.bench

import android.app.ActivityManager
import android.content.Context
import android.os.Debug
import android.os.Process
import java.io.File

/** One 100 ms sample of heap usage (probe process). */
data class MemSample(val nativeMb: Double, val javaMb: Double)

/** Pure aggregator over MemSamples: per-item peaks. */
class MemAggregator {
    private var nativePeakMb = 0.0
    private var javaPeakMb = 0.0
    private var count = 0

    @Synchronized
    fun add(sample: MemSample) {
        if (sample.nativeMb > nativePeakMb) nativePeakMb = sample.nativeMb
        if (sample.javaMb > javaPeakMb) javaPeakMb = sample.javaMb
        count++
    }

    @Synchronized
    fun reset() {
        nativePeakMb = 0.0
        javaPeakMb = 0.0
        count = 0
    }

    @Synchronized
    fun nativePeakMb(): Double = nativePeakMb

    @Synchronized
    fun javaPeakMb(): Double = javaPeakMb

    @Synchronized
    fun sampleCount(): Int = count
}

/** Parsers for /proc/self/status fields (pure, JVM-testable). */
object ProcStatus {
    /** Returns the value of `key` in kB, or -1 when absent/unreadable. */
    fun parseKb(statusText: String, key: String): Long {
        for (line in statusText.lineSequence()) {
            if (line.startsWith("$key:")) {
                val rest = line.substring(key.length + 1).trim()
                return rest.substringBefore(' ').toLongOrNull() ?: -1L
            }
        }
        return -1L
    }

    fun vmHwmMb(statusText: String): Double = vmMb(statusText, "VmHWM")

    fun vmRssMb(statusText: String): Double = vmMb(statusText, "VmRSS")

    private fun vmMb(statusText: String, key: String): Double {
        val kb = parseKb(statusText, key)
        return if (kb < 0) -1.0 else kb / 1024.0
    }

    fun readSelfStatus(): String = try {
        File("/proc/self/status").readText()
    } catch (e: Exception) {
        ""
    }
}

/**
 * Device-side sampler (FileVcRun pattern from MicMask): daemon thread every
 * 100 ms records native heap (Debug.getNativeHeapAllocatedSize) and managed
 * heap (Runtime total-free). PSS snapshots via ActivityManager.
 */
class AndroidMemSampler {
    val aggregator = MemAggregator()
    @Volatile private var running = false
    private var thread: Thread? = null

    fun start() {
        if (running) return
        running = true
        thread = Thread({
            while (running) {
                try {
                    val nativeMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
                    val rt = Runtime.getRuntime()
                    val javaMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
                    aggregator.add(MemSample(nativeMb, javaMb))
                } catch (e: Exception) {
                    // sampling must never break a benchmark run
                }
                try {
                    Thread.sleep(100)
                } catch (e: InterruptedException) {
                    break
                }
            }
        }, "memsampler").apply { isDaemon = true; start() }
    }

    fun stop() {
        running = false
        thread?.interrupt()
        thread = null
    }

    companion object {
        /** Total PSS of this process in MiB, or -1 when unavailable. */
        fun pssMb(context: Context): Double {
            return try {
                val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
                val infos = am.getProcessMemoryInfo(intArrayOf(Process.myPid()))
                if (infos.isNullOrEmpty()) -1.0 else infos[0].totalPss / 1024.0
            } catch (e: Exception) {
                -1.0
            }
        }
    }
}
