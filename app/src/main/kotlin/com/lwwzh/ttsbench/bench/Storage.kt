package com.lwwzh.ttsbench.bench

import java.io.File

/** Filesystem size helpers (pack scanning + UI storage display). */
object Storage {
    fun dirSize(file: File): Long {
        if (!file.exists()) return 0L
        if (file.isFile) return file.length()
        var total = 0L
        file.walkTopDown().forEach { if (it.isFile) total += it.length() }
        return total
    }

    fun humanBytes(bytes: Long): String {
        if (bytes < 1024) return "$bytes B"
        val units = arrayOf("KiB", "MiB", "GiB")
        var v = bytes.toDouble()
        var u = -1
        while (v >= 1024 && u < units.lastIndex) {
            v /= 1024.0
            u++
        }
        return "%.1f %s".format(v, units[u])
    }
}
