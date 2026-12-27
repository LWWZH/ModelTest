package com.lwwzh.ttsbench.tts

import org.json.JSONArray
import org.json.JSONObject

/** An added (special) token that must be split out before byte-level BPE. */
data class AddedToken(val text: String, val id: Int, val special: Boolean)

/**
 * Byte-level BPE matching the tokenizers-library ByteLevel model used by
 * Qwen2-family tokenizer.json: split added/special tokens, pre-tokenize with
 * the ByteLevel regex, map bytes to the unicode byte alphabet, then apply
 * merges by ascending rank. Vocab/merges come from the pack's tokenizer.json.
 */
class BpeTokenizer(
    private val vocab: Map<String, Int>,
    merges: List<Pair<String, String>>,
    private val addedTokens: List<AddedToken>,
    private val pattern: String = DEFAULT_PATTERN,
    // Post-processor BOS/EOS (M5/Llama-style template processing). Null for
    // Qwen2, whose tokenizer.json adds neither - behavior unchanged there.
    private val bosId: Int? = null,
    private val eosId: Int? = null,
) {
    private val ranks: Map<Pair<String, String>, Int> =
        merges.withIndex().associate { (i, p) -> p to i }
    private val addedByText: List<AddedToken> = addedTokens.sortedByDescending { it.text.length }
    // NOTE: Android ICU regex rejects both the (?U) inline flag and the
    // UNICODE_CHARACTER_CLASS compile flag (caught by on-device smoke).
    // ICU character classes are Unicode-aware by default; on desktop JVM
    // \p{...} classes are Unicode too, only \s differs for exotic spaces.
    private val regexPattern: java.util.regex.Pattern = compilePattern(pattern)

    fun encode(text: String): IntArray {
        val out = ArrayList<Int>()
        bosId?.let { out += it }
        var i = 0
        val plain = StringBuilder()
        fun flushPlain() {
            if (plain.isNotEmpty()) {
                out += encodePlain(plain.toString())
                plain.clear()
            }
        }
        while (i < text.length) {
            val hit = addedByText.firstOrNull { text.startsWith(it.text, i) }
            if (hit != null) {
                flushPlain()
                out += hit.id
                i += hit.text.length
            } else {
                plain.append(text[i])
                i++
            }
        }
        flushPlain()
        eosId?.let { out += it }
        return out.toIntArray()
    }

    private fun encodePlain(chunk: String): List<Int> {
        val out = ArrayList<Int>()
        val matcher = regexPattern.matcher(chunk)
        var coveredEnd = 0
        fun encodePiece(piece: String) {
            if (piece.isEmpty()) return
            val word = piece.toByteArray(Charsets.UTF_8).map { BYTE_TO_UNICODE[it.toInt() and 0xFF]!! }
            val merged = bpe(word)
            for (tok in merged) {
                val id = vocab[tok]
                    ?: throw IllegalArgumentException("token not in vocab: '$tok'")
                out += id
            }
        }
        // The pre-tokenizer pattern should cover the whole chunk; encode any
        // gap explicitly instead of silently dropping unmatched characters
        // (upstream M5 Tokenizer.java does the same).
        while (matcher.find()) {
            if (matcher.start() > coveredEnd) {
                encodePiece(chunk.substring(coveredEnd, matcher.start()))
            }
            encodePiece(matcher.group())
            coveredEnd = matcher.end()
        }
        if (coveredEnd < chunk.length) {
            encodePiece(chunk.substring(coveredEnd))
        }
        return out
    }

    private fun bpe(word: List<String>): List<String> {
        var symbols = word
        while (symbols.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until symbols.size - 1) {
                val pair = symbols[i] to symbols[i + 1]
                val rank = ranks[pair] ?: continue
                if (rank < bestRank) {
                    bestRank = rank
                    bestPair = pair
                }
            }
            if (bestPair == null) break
            val merged = ArrayList<String>(symbols.size)
            var i = 0
            while (i < symbols.size) {
                if (i < symbols.size - 1 && symbols[i] == bestPair.first && symbols[i + 1] == bestPair.second) {
                    merged += symbols[i] + symbols[i + 1]
                    i += 2
                } else {
                    merged += symbols[i]
                    i++
                }
            }
            symbols = merged
        }
        return symbols
    }

    companion object {
        /**
         * Compile [pattern], falling back to the ICU-safe default when the
         * pack-declared pattern uses constructs Android ICU rejects (e.g.
         * (?U)). Never throws PatternSyntaxException into load().
         */
        fun compilePattern(pattern: String): java.util.regex.Pattern {
            try {
                return java.util.regex.Pattern.compile(pattern)
            } catch (e: java.util.regex.PatternSyntaxException) {
                val sanitized = pattern.replace("(?U)", "").replace("(?u)", "")
                try {
                    return java.util.regex.Pattern.compile(sanitized)
                } catch (e2: java.util.regex.PatternSyntaxException) {
                    return java.util.regex.Pattern.compile(DEFAULT_PATTERN)
                }
            }
        }

        /**
         * Qwen2 ByteLevel Split pattern exactly as serialized by transformers
         * (verified against tools/tokenizer-vectors.json). Note `\p{N}` is a
         * single digit char and the newline run is `\s*[\r\n]+`.
         */
        const val DEFAULT_PATTERN =
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

        /** byte (0..255) -> unicode char, GPT-2 bytes_to_unicode table. */
        val BYTE_TO_UNICODE: Map<Int, String> = run {
            val bs = ArrayList<Int>()
            for (b in 33..126) bs += b
            for (b in 161..172) bs += b
            for (b in 174..255) bs += b
            val cs = ArrayList<Int>(bs)
            var n = 0
            for (b in 0..255) {
                if (b !in bs) {
                    bs += b
                    cs += 256 + n
                    n++
                }
            }
            bs.zip(cs).associate { (b, c) -> b to c.toChar().toString() }
        }

        fun fromTokenizerJson(jsonText: String, bosId: Int? = null, eosId: Int? = null): BpeTokenizer {
            val root = JSONObject(jsonText)
            val model = root.getJSONObject("model")
            val vocabObj = model.getJSONObject("vocab")
            val vocab = HashMap<String, Int>(vocabObj.length())
            vocabObj.keys().forEach { k -> vocab[k] = vocabObj.getInt(k) }

            val mergesArr = model.getJSONArray("merges")
            val merges = ArrayList<Pair<String, String>>(mergesArr.length())
            for (i in 0 until mergesArr.length()) {
                val m = mergesArr.get(i)
                when (m) {
                    is String -> {
                        val parts = m.split(" ", limit = 2)
                        require(parts.size == 2) { "bad merge entry: $m" }
                        merges += parts[0] to parts[1]
                    }
                    is JSONArray -> merges += m.getString(0) to m.getString(1)
                    is JSONObject -> merges += m.getString("0") to m.getString("1")
                }
            }

            val added = ArrayList<AddedToken>()
            if (root.has("added_tokens")) {
                val arr = root.getJSONArray("added_tokens")
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    added += AddedToken(
                        text = o.getString("content"),
                        id = o.getInt("id"),
                        special = o.optBoolean("special", false),
                    )
                }
            }

            var pattern = DEFAULT_PATTERN
            fun patternOf(node: Any?): String? = when (node) {
                is String -> node
                is JSONObject -> node.optString("Regex").ifEmpty { null }
                else -> null
            }
            val pre = root.optJSONObject("pre_tokenizer")
            patternOf(pre?.opt("pattern"))?.let { pattern = it }
            if (pattern == DEFAULT_PATTERN && pre != null && pre.optJSONArray("pretokenizers") != null) {
                // Sequence pre-tokenizer: take the first Split step's Regex.
                val seq = pre.getJSONArray("pretokenizers")
                for (i in 0 until seq.length()) {
                    val step = seq.optJSONObject(i) ?: continue
                    patternOf(step.opt("pattern"))?.let { pattern = it; break }
                }
            }
            return BpeTokenizer(vocab, merges, added, pattern, bosId, eosId)
        }
    }
}
