package com.lwwzh.ttsbench.bench

enum class SuiteKind { QUICK, FULL, SINGLE }

/** One executable unit: pack + threads + corpus text (+ warmup flag). */
data class PlanItem(
    val packName: String,
    val threads: Int,
    val corpusItem: CorpusItem,
    val warmup: Boolean,
    val repeatIndex: Int, // -1 for warmup
)

object SuitePlanner {
    // QUICK compressed protocol (on-device pace ~0.5s/frame makes the original
    // per-corpus warmup + 3 repeats everywhere take ~35 min for QUICK):
    // ONE warmup per (pack, threads) load - it exercises every graph, so
    // per-corpus warmups added nothing but time - plus measured repeats:
    // short texts 3x (cheap, keeps median robust), long texts 2x (they
    // dominate wall time and self-average over hundreds of frames).
    const val REPEATS_SHORT = 3
    const val REPEATS_LONG = 2

    // FULL follows the MicMask TtsBench (feat/tts) standard instead: per
    // (pack, threads, corpus) 1 warmup + FULL_REPEATS measured, median - the
    // same count for long texts (no long-text discount). QUICK above is
    // deliberately unchanged (frozen headline protocol).
    const val FULL_REPEATS = 3

    fun repeatsFor(item: CorpusItem, kind: SuiteKind): Int = when (kind) {
        SuiteKind.FULL -> FULL_REPEATS
        else -> if (item.length == TextLength.LONG) REPEATS_LONG else REPEATS_SHORT
    }

    val FULL_THREADS = listOf(1, 2, 4, 8)
    const val QUICK_THREADS = 4

    /** Thread tiers offered in the UI spinners (SINGLE + FULL single-tier choices). */
    val THREAD_CHOICES = listOf(1, 2, 4, 6, 8)

    /**
     * QUICK: the int4 pack, threads=4 (headline is INT4-by-definition; never
     * silently substitute another precision). Fails if no INT4 pack installed.
     * Order kind-specific: pack -> threads, then QUICK emits ONE warmup (first
     * corpus item only) per load, FULL emits one warmup per corpus item.
     * FULL: every pack x [fullThreads] x corpus, each preceded by a warmup.
     * [fullThreads] defaults to the full sweep {1,2,4,8}; the app may pass a
     * single tier (MicMask-style one-tier runs). QUICK ignores [fullThreads].
     */
    fun plan(
        packs: List<PackInfo>,
        kind: SuiteKind,
        corpus: List<CorpusItem>,
        fullThreads: List<Int> = FULL_THREADS,
    ): List<PlanItem> {
        require(packs.isNotEmpty()) { "no model packs installed" }
        if (kind == SuiteKind.FULL) {
            require(fullThreads.isNotEmpty() && fullThreads.all { it >= 1 }) {
                "FULL threads must be a non-empty list of tiers >= 1, got $fullThreads"
            }
        }
        val selected: List<PackInfo>
        val threadsByPack: (PackInfo) -> List<Int>
        when (kind) {
            SuiteKind.QUICK -> {
                selected = listOf(
                    packs.firstOrNull { it.isInt4 }
                        ?: throw IllegalArgumentException(
                            "QUICK requires an INT4 pack (headline = INT4, threads=4); " +
                                "installed: ${packs.joinToString { it.precisionDir }}"
                        )
                )
                threadsByPack = { listOf(QUICK_THREADS) }
            }
            SuiteKind.FULL -> {
                selected = packs
                threadsByPack = { fullThreads }
            }
            SuiteKind.SINGLE -> throw IllegalArgumentException("SINGLE is built directly, not planned")
        }
        val out = ArrayList<PlanItem>()
        for (pack in selected) {
            for (threads in threadsByPack(pack)) {
                corpus.forEachIndexed { ci, item ->
                    if (kind == SuiteKind.FULL || ci == 0) {
                        out += PlanItem(pack.name, threads, item, warmup = true, repeatIndex = -1)
                    }
                    for (r in 0 until repeatsFor(item, kind)) {
                        out += PlanItem(pack.name, threads, item, warmup = false, repeatIndex = r)
                    }
                }
            }
        }
        return out
    }

    /**
     * Per-item wall-clock timeout. Started at perftest-style 180s/300s, raised
     * after desktop preflight measured ~3.3 s/frame for INT4 CPU generation
     * (long corpus item ≈ 22 min at that pace): short 900s, long 2700s.
     */
    fun timeoutMsFor(item: PlanItem): Long =
        if (item.corpusItem.length == TextLength.LONG) 2_700_000L else 900_000L

    fun measuredCount(plan: List<PlanItem>): Int = plan.count { !it.warmup }
}
