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
    const val REPEATS = 3 // measured repeats after 1 warmup (protocol)

    val FULL_THREADS = listOf(1, 2, 4, 8)
    const val QUICK_THREADS = 4

    /**
     * QUICK: the int4 pack if present (else first pack), threads=4.
     * FULL: every pack x threads {1,2,4,8}.
     * Order: pack -> threads -> corpus -> warmup, then repeats.
     */
    fun plan(packs: List<PackInfo>, kind: SuiteKind, corpus: List<CorpusItem>): List<PlanItem> {
        require(packs.isNotEmpty()) { "no model packs installed" }
        val selected: List<PackInfo>
        val threadsByPack: (PackInfo) -> List<Int>
        when (kind) {
            SuiteKind.QUICK -> {
                selected = listOf(packs.firstOrNull { it.isInt4 } ?: packs.first())
                threadsByPack = { listOf(QUICK_THREADS) }
            }
            SuiteKind.FULL -> {
                selected = packs
                threadsByPack = { FULL_THREADS }
            }
            SuiteKind.SINGLE -> throw IllegalArgumentException("SINGLE is built directly, not planned")
        }
        val out = ArrayList<PlanItem>()
        for (pack in selected) {
            for (threads in threadsByPack(pack)) {
                for (item in corpus) {
                    out += PlanItem(pack.name, threads, item, warmup = true, repeatIndex = -1)
                    for (r in 0 until REPEATS) {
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
