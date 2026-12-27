package com.lwwzh.ttsbench.bench

import android.content.Context
import android.os.Build
import android.os.PowerManager

/** Shared device-status reads (main process suite runner + probe process). */
object DeviceStatus {
    /** PowerManager thermal status (THERMAL_STATUS_SEVERE=3), API29+; -1 below. */
    fun thermalStatus(context: Context): Int {
        return try {
            if (Build.VERSION.SDK_INT >= 29) {
                val pm = context.getSystemService(PowerManager::class.java)
                pm?.currentThermalStatus ?: -1
            } else -1
        } catch (e: Exception) {
            -1
        }
    }

    /** PowerManager thermal headroom (0..1), API30+; -1 below/unavailable (MicMask TtsBench parity). */
    fun thermalHeadroom(context: Context): Double {
        return try {
            if (Build.VERSION.SDK_INT >= 30) {
                val pm = context.getSystemService(PowerManager::class.java)
                pm?.getThermalHeadroom(0)?.toDouble() ?: -1.0
            } else -1.0
        } catch (e: Exception) {
            -1.0
        }
    }
}
