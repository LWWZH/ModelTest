package com.lwwzh.ttsbench.tts

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.random.Random

/**
 * Sampling helpers mirroring onnx-community inference.py (_sample /
 * _apply_repetition_penalty) with double-precision math like the numpy path.
 */
object Sampling {

    /** Indices suppressed each step: [vocab-1024, vocab) except codec EOS. */
    fun suppressIndices(vocab: Int, codecEos: Int): IntArray {
        val from = maxOf(0, vocab - 1024)
        return IntArray(vocab - from - 1) { i ->
            val idx = from + i
            if (idx < codecEos) idx else idx + 1
        }
    }

    fun applySuppression(logits: DoubleArray, suppress: IntArray) {
        for (i in suppress) {
            if (i in logits.indices) logits[i] = Double.NEGATIVE_INFINITY
        }
    }

    /** HF repetition penalty: divide positives by penalty, multiply negatives. */
    fun applyRepetitionPenalty(logits: DoubleArray, prevIds: Collection<Int>, penalty: Double) {
        if (penalty == 1.0 || prevIds.isEmpty()) return
        for (idx in prevIds.toSet()) {
            if (idx !in logits.indices) continue
            val sc = logits[idx]
            logits[idx] = if (sc < 0) sc * penalty else sc / penalty
        }
    }

    /**
     * Sample one token. Greedy when !doSample or temperature<=0.
     * top-k keeps the k-th largest logit as threshold (ties kept), matching
     * numpy partition semantics in inference.py.
     */
    fun sample(
        logitsIn: DoubleArray,
        doSample: Boolean,
        topK: Int,
        topP: Double,
        temperature: Double,
        rng: Random,
    ): Int {
        val n = logitsIn.size
        var bestIdx = 0
        var bestVal = logitsIn[0]
        for (i in 1 until n) {
            if (logitsIn[i] > bestVal) {
                bestVal = logitsIn[i]
                bestIdx = i
            }
        }
        if (!doSample || temperature <= 0.0) return bestIdx

        val logits = DoubleArray(n) { logitsIn[it] / max(temperature, 1e-6) }
        if (topK > 0) {
            val k = minOf(topK, n)
            val sortedDesc = logits.sortedDescending()
            val kth = sortedDesc[k - 1]
            for (i in 0 until n) {
                if (logits[i] < kth) logits[i] = Double.NEGATIVE_INFINITY
            }
        }
        var maxLogit = Double.NEGATIVE_INFINITY
        for (v in logits) if (v > maxLogit) maxLogit = v
        val probs = DoubleArray(n) { if (logits[it] == Double.NEGATIVE_INFINITY) 0.0 else exp(logits[it] - maxLogit) }
        var sum = probs.sum()
        if (sum <= 0.0 || !sum.isFinite()) return bestIdx
        for (i in 0 until n) probs[i] /= sum

        var p = probs
        if (topP > 0.0 && topP < 1.0) {
            val order = probs.indices.sortedByDescending { probs[it] }
            var cum = 0.0
            var cut = order.size
            for ((pos, idx) in order.withIndex()) {
                cum += probs[idx]
                if (cum >= topP) {
                    cut = pos + 1
                    break
                }
            }
            val keep = order.subList(0, cut).toSet()
            val filtered = DoubleArray(n) { if (it in keep) probs[it] else 0.0 }
            val fsum = filtered.sum()
            if (fsum > 0.0) {
                for (i in 0 until n) filtered[i] /= fsum
                p = filtered
            }
        }
        // linear scan with a uniform draw (roulette)
        var r = rng.nextDouble()
        for (i in 0 until n) {
            r -= p[i]
            if (r <= 0.0) return i
        }
        return bestIdx
    }

    /** log-softmax helper kept for parity checks / debugging (not hot path). */
    fun logSoftmaxMax(logits: DoubleArray): Double {
        var m = Double.NEGATIVE_INFINITY
        for (v in logits) if (v > m) m = v
        var s = 0.0
        for (v in logits) s += exp(v - m)
        return m + ln(s)
    }
}
