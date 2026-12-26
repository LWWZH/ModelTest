package com.lwwzh.ttsbench.bench

import org.json.JSONObject
import java.io.File
import java.io.InputStream

enum class TextLength { SHORT, LONG }

/** One corpus entry: fixed test text + the speaker/language pairing used for it. */
data class CorpusItem(
    val id: String,
    val language: String,
    val speaker: String,
    val length: TextLength,
    val text: String,
)

object Corpus {
    /** Canonical corpus lives in app assets (single source; PC tools read the same file). */
    fun loadFromAssets(
        open: (String) -> InputStream,
        path: String = "corpus.json",
    ): List<CorpusItem> = open(path).use { parse(it.readBytes().toString(Charsets.UTF_8)) }

    fun loadFromFile(file: File): List<CorpusItem> =
        parse(file.readText(Charsets.UTF_8))

    fun parse(jsonText: String): List<CorpusItem> {
        val root = JSONObject(jsonText)
        val arr = root.getJSONArray("items")
        val out = ArrayList<CorpusItem>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out += CorpusItem(
                id = o.getString("id"),
                language = o.getString("language"),
                speaker = o.getString("speaker"),
                length = if (o.optString("length", "").equals("long", ignoreCase = true)) {
                    TextLength.LONG
                } else {
                    TextLength.SHORT
                },
                text = o.getString("text"),
            )
        }
        require(out.isNotEmpty()) { "corpus has no items" }
        return out
    }
}
