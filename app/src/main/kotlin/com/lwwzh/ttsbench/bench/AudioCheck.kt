package com.lwwzh.ttsbench.bench

import kotlin.math.sqrt

/** Pure audio sanity metrics over generated samples (no Android deps). */
object AudioCheck {
    /** Silence threshold on RMS; below this a run is flagged SILENT. */
    const val SILENCE_RMS = 1e-4

    fun rms(samples: FloatArray): Double {
        if (samples.isEmpty()) return 0.0
        var sum = 0.0
        for (s in samples) sum += (s * s).toDouble()
        return sqrt(sum / samples.size)
    }

    fun peakAbs(samples: FloatArray): Float {
        var peak = 0f
        for (s in samples) {
            val a = kotlin.math.abs(s)
            if (a > peak) peak = a
        }
        return peak
    }

    fun isSilent(samples: FloatArray): Boolean = rms(samples) < SILENCE_RMS

    fun isClipped(samples: FloatArray): Boolean = peakAbs(samples) > 0.999f
}

