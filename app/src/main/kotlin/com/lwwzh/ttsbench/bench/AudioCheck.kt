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

/** Minimal PCM16 WAV writer (little-endian, mono) shared by probe + tools parity. */
object WavIo {
    fun writePcm16(file: java.io.File, samples: FloatArray, sampleRate: Int) {
        file.parentFile?.mkdirs()
        val dataBytes = samples.size * 2
        java.io.RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(0)
            raf.write(header(sampleRate, dataBytes))
            val buf = ByteArray(8192)
            var bi = 0
            for (i in samples.indices) {
                val v = (samples[i].coerceIn(-1f, 1f) * 32767f).toInt()
                buf[bi++] = (v and 0xFF).toByte()
                buf[bi++] = ((v shr 8) and 0xFF).toByte()
                if (bi == buf.size) {
                    raf.write(buf)
                    bi = 0
                }
            }
            if (bi > 0) raf.write(buf, 0, bi)
        }
    }

    internal fun header(sampleRate: Int, dataBytes: Int): ByteArray {
        val h = ByteArray(44)
        fun putAscii(off: Int, s: String) = s.forEachIndexed { i, c -> h[off + i] = c.code.toByte() }
        fun putInt(off: Int, v: Int) {
            h[off] = (v and 0xFF).toByte()
            h[off + 1] = ((v shr 8) and 0xFF).toByte()
            h[off + 2] = ((v shr 16) and 0xFF).toByte()
            h[off + 3] = ((v shr 24) and 0xFF).toByte()
        }
        fun putShort(off: Int, v: Int) {
            h[off] = (v and 0xFF).toByte()
            h[off + 1] = ((v shr 8) and 0xFF).toByte()
        }
        putAscii(0, "RIFF"); putInt(4, 36 + dataBytes); putAscii(8, "WAVE")
        putAscii(12, "fmt "); putInt(16, 16); putShort(20, 1); putShort(22, 1)
        putInt(24, sampleRate); putInt(28, sampleRate * 2); putShort(32, 2); putShort(34, 16)
        putAscii(36, "data"); putInt(40, dataBytes)
        return h
    }
}
