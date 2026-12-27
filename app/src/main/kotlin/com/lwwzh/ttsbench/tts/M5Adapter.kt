package com.lwwzh.ttsbench.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.max
import kotlin.random.Random

/**
 * M5-TTS-50M adapter: Kotlin port of upstream infer_onnx.py generate() (and
 * the upstream Android demo's M5Engine.java), behind [TtsBackend].
 *
 * Differences from Qwen3Adapter, all model-forced:
 * - Voice cloning only: a reference voice's codec codes ship in the pack
 *   (upstream/voices.json, encoded at pack time); there are no preset
 *   speakers and no on-device codec encoder.
 * - Sampling (topk=10, temperature=0.9) is baked into depth_frame.onnx; the
 *   host supplies exponential noise only. Most GenerationParams fields are
 *   therefore ignored by this adapter (seed and the frames cap are used);
 *   they are still recorded verbatim per run by the harness.
 * - Embeddings are external FP32 .npy files, memory-mapped via [NpyMatrix].
 * - The cached codec decoder is stateful (KV past + conv states from
 *   codec_cached.json); it is primed with the reference codes, then fed
 *   generated frames incrementally so first-chunk latency (TTFA) is measured.
 *
 * Session options follow the harness rule (ALL_OPT + intra-op threads only)
 * for cross-model comparability; the upstream demo additionally sets
 * inter-op=1/sequential/no-spin. That divergence is logged at load.
 */
class M5Adapter : TtsBackend {
    override val type: String = TYPE

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var backbone: OrtSession? = null
    private var depthFrame: OrtSession? = null
    private var codecDecoder: OrtSession? = null
    private var textEmb: NpyMatrix? = null
    private var audioEmb: NpyMatrix? = null
    private var tokenizer: BpeTokenizer? = null
    private var meta: JSONObject? = null
    private var codecMeta: JSONObject? = null
    private var voices: List<Voice> = emptyList()
    private var ortVersion: String = ""

    /** A reference voice: codec codes pre-encoded at pack time. */
    data class Voice(val name: String, val referenceText: String, val codes: List<IntArray>)

    override fun capabilities(packDir: File): Capabilities = capabilitiesFor(packDir)

    override fun load(packDir: File, threads: Int, log: (String) -> Unit): LoadResult {
        close()
        val t0 = System.nanoTime()
        val upstream = File(packDir, "upstream")
        val graphsDir = File(packDir, "graphs")
        try {
            meta = JSONObject(File(upstream, "model_manifest.json").readText())
            val m = meta!!
            fun reqInt(key: String, expected: Int) {
                val v = m.getInt(key)
                if (v != expected) throw IllegalStateException("unsupported M5 bundle: $key=$v != $expected")
            }
            if (m.getString("architecture") != "m5-llama-rq16-qwen3-12hz") {
                throw IllegalStateException("unsupported M5 architecture: ${m.getString("architecture")}")
            }
            reqInt("layers", 8); reqInt("kv_heads", 2); reqInt("head_dim", 64)
            reqInt("hidden_size", 512); reqInt("codebooks", 16)
            reqInt("audio_vocab", 2051); reqInt("sample_rate", 24000); reqInt("hop_length", 1920)

            codecMeta = JSONObject(File(upstream, "codec_cached.json").readText())
            val cm = codecMeta!!
            if (cm.getInt("layers") != 8 || cm.getInt("kv_heads") != 16 || cm.getInt("head_dim") != 64) {
                throw IllegalStateException("unsupported M5 cached-codec shape in codec_cached.json")
            }

            val tokText = File(upstream, "tokenizer.json").readText()
            val tokJson = JSONObject(tokText)
            val bosId = addedTokenId(tokJson, "<|begin_of_text|>")
                ?: throw IllegalStateException("tokenizer.json has no <|begin_of_text|> added token")
            val eosId = addedTokenId(tokJson, "<|end_of_text|>")
                ?: throw IllegalStateException("tokenizer.json has no <|end_of_text|> added token")
            tokenizer = BpeTokenizer.fromTokenizerJson(tokText, bosId, eosId)

            textEmb = NpyMatrix(File(upstream, "text_embeddings.npy"))
            audioEmb = NpyMatrix(File(upstream, "audio_embeddings.npy"))
            if (textEmb!!.columns != m.getInt("hidden_size")) {
                throw IllegalStateException("text_embeddings columns ${textEmb!!.columns} != hidden_size")
            }
            if (audioEmb!!.columns != m.getInt("hidden_size") ||
                audioEmb!!.rows != m.getInt("codebooks") * m.getInt("audio_vocab")
            ) {
                throw IllegalStateException(
                    "audio_embeddings shape ${audioEmb!!.rows}x${audioEmb!!.columns} != ${16 * 2051}x512"
                )
            }
            log("embeddings mmap: text ${textEmb!!.rows}x${textEmb!!.columns}, audio ${audioEmb!!.rows}x${audioEmb!!.columns}")

            val voicesJson = JSONObject(File(upstream, "voices.json").readText())
            voices = parseVoices(voicesJson.toString())
            // The shipped codes are only valid for the encoder that made
            // them; cross-check against the pack's codec identity record.
            val identityFile = File(upstream, "codec_identity.json")
            if (identityFile.isFile && voicesJson.has("encoder_sha256")) {
                val identity = JSONObject(identityFile.readText()).getString("encoder_sha256")
                val voicesEncoder = voicesJson.getString("encoder_sha256")
                if (identity != voicesEncoder) {
                    throw IllegalStateException("voices.json encoder_sha256 != codec_identity.json (voice/codec mismatch)")
                }
            }
            log("voices: ${voices.map { it.name }} (frames=${voices.map { it.codes.size }})")

            val options = OrtSession.SessionOptions()
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.setIntraOpNumThreads(threads)
            try {
                fun open(name: String): OrtSession {
                    val f = File(graphsDir, "$name.onnx")
                    if (!f.isFile) throw IllegalStateException("missing M5 graph ${f.absolutePath}")
                    val s = env.createSession(f.absolutePath, options)
                    log("loaded $name inputs=${s.inputNames} outputs=${s.outputNames}")
                    return s
                }
                backbone = open("backbone")
                depthFrame = open("depth_frame")
                codecDecoder = open("codec_decoder_cached")
            } finally {
                try { options.close() } catch (e: Exception) { }
            }
            log(
                "session options: ALL_OPT + intra=$threads (harness rule); upstream M5 demo " +
                    "additionally uses inter=1, sequential execution, no-spin"
            )
        } catch (t: Throwable) {
            close()
            throw t
        }
        ortVersion = try { env.version } catch (e: Exception) { "unknown" }
        val loadMs = (System.nanoTime() - t0) / 1_000_000
        log("M5Adapter loaded in ${loadMs}ms threads=$threads ort=$ortVersion")
        return LoadResult(loadMs, ortVersion)
    }

    override fun close() {
        for (s in listOf(backbone, depthFrame, codecDecoder)) {
            try { s?.close() } catch (e: Exception) { }
        }
        backbone = null; depthFrame = null; codecDecoder = null
        try { textEmb?.close() } catch (e: Exception) { }
        try { audioEmb?.close() } catch (e: Exception) { }
        textEmb = null; audioEmb = null
        tokenizer = null
        meta = null
        codecMeta = null
        voices = emptyList()
    }

    // ── tensor helpers ────────────────────────────────────────────────────────

    private fun floatTensor(values: FloatArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(values), shape)

    private fun longTensor(values: LongArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, LongBuffer.wrap(values), shape)

    private fun zerosTensor(shape: LongArray): OnnxTensor {
        var count = 1L
        for (d in shape) count *= d
        return floatTensor(FloatArray(count.toInt()), shape)
    }

    private fun resultTensor(result: OrtSession.Result, name: String): OnnxTensor {
        val value = result.get(name).orElseThrow { IllegalStateException("missing output: $name") }
        return value as? OnnxTensor ?: throw IllegalStateException("output $name is not a tensor")
    }

    private fun nanoMs(from: Long): Long = (System.nanoTime() - from) / 1_000_000

    // ── synthesis ─────────────────────────────────────────────────────────────

    override fun synthesize(request: SynthRequest, onProgress: (framesDone: Int) -> Unit): SynthResult {
        val m = meta ?: error("adapter not loaded")
        val cm = codecMeta ?: error("adapter not loaded")
        val tok = tokenizer ?: error("tokenizer not loaded")
        val textMatrix = textEmb ?: error("adapter not loaded")
        val audioMatrix = audioEmb ?: error("adapter not loaded")
        val bb = backbone ?: error("adapter not loaded")
        val depth = depthFrame ?: error("adapter not loaded")
        val codec = codecDecoder ?: error("adapter not loaded")

        require(request.text.isNotBlank()) { "text must be non-empty" }
        val voice = resolveVoice(voices, request.speaker)
        val conditioned = buildConditionedText(voice.referenceText, request.text, request.language)
        val maxFrames = min(max(request.params.maxNewTokens, 1), MAX_FRAMES)
        val minFrames = m.getInt("min_frames")
        val maxSequence = m.getInt("max_sequence")

        val timings = StageTimings()
        val tStart = System.nanoTime()
        val tFront = System.nanoTime()

        val ids = tok.encode(conditioned)
        val promptCodes = voice.codes
        val length = ids.size + promptCodes.size
        require(length + maxFrames <= maxSequence) {
            "reference + text + generation budget exceed max_sequence ($length+$maxFrames > $maxSequence)"
        }
        val prefix = FloatArray(length * HIDDEN)
        val prefixBuf = FloatBuffer.wrap(prefix)
        for (id in ids) textMatrix.copyRow(id, prefixBuf)
        val audioSum = FloatArray(HIDDEN)
        for (row in promptCodes) {
            audioSum.fill(0f)
            for (j in 0 until CODEBOOKS) audioMatrix.addRow(row[j] + 1 + j * AUDIO_VOCAB, audioSum)
            prefixBuf.put(audioSum)
        }
        prefixBuf.rewind()
        timings.frontendMs = nanoMs(tFront)

        // Codec state (lazy: created at priming, mirrors upstream CodecState).
        val convShapes: List<LongArray> = ArrayList<LongArray>().apply {
            val states = cm.getJSONArray("states")
            for (i in 0 until states.length()) {
                val shapeArr = states.getJSONObject(i).getJSONArray("shape")
                add(LongArray(shapeArr.length()) { shapeArr.getLong(it) })
            }
        }
        val codecPastShape = longArrayOf(
            cm.getInt("layers").toLong(), 2L, 1L, cm.getInt("kv_heads").toLong(), 0L, cm.getInt("head_dim").toLong()
        )
        val codecInitial = ArrayList<OnnxTensor>()
        var codecResult: OrtSession.Result? = null
        var codecOffset = 0L
        var codecPrimed = false
        var vocoderMs = 0L

        fun runCodec(chunk: List<IntArray>): FloatArray {
            if (chunk.isEmpty()) return FloatArray(0)
            if (codecInitial.isEmpty()) {
                codecInitial += zerosTensor(codecPastShape)
                for (shape in convShapes) codecInitial += zerosTensor(shape)
            }
            val tDec = System.nanoTime()
            try {
                val flat = LongArray(CODEBOOKS * chunk.size)
                for (c in 0 until CODEBOOKS) {
                    for (i in chunk.indices) flat[c * chunk.size + i] = chunk[i][c].toLong()
                }
                val codesT = longTensor(flat, longArrayOf(1, CODEBOOKS.toLong(), chunk.size.toLong()))
                val offsetT = longTensor(longArrayOf(codecOffset), longArrayOf(1))
                val feed = HashMap<String, OnnxTensor>()
                feed["codes"] = codesT
                feed["offset"] = offsetT
                val prev = codecResult
                feed["past"] = if (prev == null) codecInitial[0] else resultTensor(prev, "present")
                for (i in convShapes.indices) {
                    feed["conv_$i"] = if (prev == null) codecInitial[i + 1] else resultTensor(prev, "next_conv_$i")
                }
                val next: OrtSession.Result
                try {
                    next = codec.run(feed)
                } finally {
                    try { codesT.close() } catch (e: Exception) { }
                    try { offsetT.close() } catch (e: Exception) { }
                }
                val audioBuf = resultTensor(next, "audio").floatBuffer
                val audio = FloatArray(audioBuf.remaining())
                audioBuf.get(audio)
                prev?.close()
                codecResult = next
                codecOffset += chunk.size
                return audio
            } finally {
                vocoderMs += nanoMs(tDec)
            }
        }

        val rng = Random(request.params.seed)
        val noise = FloatArray(CODEBOOKS * AUDIO_VOCAB)
        val generated = ArrayList<IntArray>()
        val decodedPieces = ArrayList<FloatArray>()
        var decodedFrames = 0
        var backboneResult: OrtSession.Result? = null
        var depthResult: OrtSession.Result? = null
        val initialHidden = floatTensor(prefix, longArrayOf(1, length.toLong(), HIDDEN.toLong()))
        val initialPast = zerosTensor(
            longArrayOf(
                m.getInt("layers").toLong(), 2L, 1L, m.getInt("kv_heads").toLong(), 0L, m.getInt("head_dim").toLong()
            )
        )
        try {
            val tPrefill = System.nanoTime()
            for (step in 0 until maxFrames) {
                val positions: LongArray = if (step == 0) {
                    LongArray(length) { it.toLong() }
                } else {
                    longArrayOf((length + step - 1).toLong())
                }
                val posT = longTensor(positions, longArrayOf(1, positions.size.toLong()))
                val bbFeed = HashMap<String, OnnxTensor>()
                bbFeed["hidden"] = depthResult?.let { resultTensor(it, "next_hidden") } ?: initialHidden
                bbFeed["past"] = backboneResult?.let { resultTensor(it, "present") } ?: initialPast
                bbFeed["positions"] = posT
                val nextBackbone: OrtSession.Result
                try {
                    nextBackbone = bb.run(bbFeed)
                } finally {
                    try { posT.close() } catch (e: Exception) { }
                }
                backboneResult?.close()
                backboneResult = nextBackbone
                if (step == 0) timings.prefillMs = nanoMs(tPrefill)

                depthResult?.close()
                depthResult = null
                for (i in noise.indices) {
                    var v = (-ln(1.0 - rng.nextDouble())).toFloat()
                    // java.lang.Float.MIN_NORMAL (smallest positive normal), as upstream.
                    if (v < 1.17549435e-38f) v = 1.17549435e-38f
                    noise[i] = v
                }
                val noiseT = floatTensor(noise, longArrayOf(CODEBOOKS.toLong(), 1, AUDIO_VOCAB.toLong()))
                val allowEosT = OnnxTensor.createTensor(env, booleanArrayOf(step > minFrames))
                val nextDepth: OrtSession.Result
                try {
                    nextDepth = depth.run(
                        mapOf(
                            "hidden" to resultTensor(backboneResult!!, "last_hidden"),
                            "noise" to noiseT,
                            "allow_eos" to allowEosT,
                        )
                    )
                } finally {
                    try { noiseT.close() } catch (e: Exception) { }
                    try { allowEosT.close() } catch (e: Exception) { }
                }
                depthResult = nextDepth

                val codesBuf = resultTensor(depthResult!!, "codes").longBuffer
                var eos = true
                val frame = IntArray(CODEBOOKS)
                for (j in 0 until CODEBOOKS) {
                    val v = codesBuf.get(j)
                    if (v != 0L) eos = false
                    frame[j] = max(0, min(2047, (v - 1).toInt()))
                }
                if (eos) {
                    if (generated.isEmpty()) throw IllegalStateException("M5 EOS before first frame")
                    break
                }
                generated += frame
                if (timings.firstFrameMs == null) timings.firstFrameMs = nanoMs(tStart)
                onProgress(generated.size)

                if (!codecPrimed) {
                    var s = 0
                    while (s < promptCodes.size) {
                        val end = min(promptCodes.size, s + PRIME_CHUNK)
                        runCodec(promptCodes.subList(s, end))
                        s = end
                    }
                    codecPrimed = true
                }
                while (generated.size - decodedFrames >= DECODE_CHUNK) {
                    val chunk = generated.subList(decodedFrames, decodedFrames + DECODE_CHUNK)
                    decodedPieces += runCodec(chunk)
                    decodedFrames += DECODE_CHUNK
                    if (timings.firstChunkMs == null) timings.firstChunkMs = nanoMs(tStart)
                }
            }
            if (decodedFrames < generated.size) {
                decodedPieces += runCodec(generated.subList(decodedFrames, generated.size))
                decodedFrames = generated.size
                if (timings.firstChunkMs == null) timings.firstChunkMs = nanoMs(tStart)
            }
        } finally {
            try { backboneResult?.close() } catch (e: Exception) { }
            try { depthResult?.close() } catch (e: Exception) { }
            try { initialHidden.close() } catch (e: Exception) { }
            try { initialPast.close() } catch (e: Exception) { }
            try { codecResult?.close() } catch (e: Exception) { }
            for (t in codecInitial) {
                try { t.close() } catch (e: Exception) { }
            }
        }

        timings.vocoderMs = vocoderMs
        timings.totalMs = nanoMs(tStart)
        timings.decodeMs = (timings.totalMs - timings.frontendMs - timings.prefillMs - vocoderMs).coerceAtLeast(0)

        var totalSamples = 0
        for (p in decodedPieces) totalSamples += p.size
        val keep = max(0, generated.size * HOP - TAIL_TRIM_SAMPLES).coerceAtMost(totalSamples)
        val samples = FloatArray(keep)
        var off = 0
        for (p in decodedPieces) {
            if (off >= keep) break
            val n = min(p.size, keep - off)
            p.copyInto(samples, off, 0, n)
            off += n
        }
        if (samples.isEmpty()) throw IllegalStateException("M5 produced no audio samples")
        return SynthResult(samples, SAMPLE_RATE, generated.size, timings)
    }

    companion object {
        const val TYPE = "m5-tts-50m-onnx"
        const val SAMPLE_RATE = 24000
        const val HOP = 1920
        const val HIDDEN = 512
        const val CODEBOOKS = 16
        const val AUDIO_VOCAB = 2051
        /** Upstream generation cap (infer_onnx.py default max_frames=500, ~40s). */
        const val MAX_FRAMES = 500
        const val DECODE_CHUNK = 32
        const val PRIME_CHUNK = 16
        /** 100 ms tail trim, matching upstream Python and Android demo. */
        const val TAIL_TRIM_SAMPLES = 2400

        val DEFAULT_LANGUAGES = listOf("Chinese", "English", "German", "French", "Japanese", "Korean")

        val CONTROL_TOKENS = listOf(
            "<|caption_begin|>", "<|caption_end|>", "<|accent_begin|>", "<|accent_end|>",
            "<|speaker_start|>", "<|speaker_end|>", "<|lang_begin|>", "<|lang_end|>",
        )

        fun buildConditionedText(referenceText: String, text: String, language: String): String {
            val combined = referenceText.trim() + text.trim()
            for (token in CONTROL_TOKENS) {
                require(!combined.contains(token)) { "text contains reserved control token $token" }
            }
            val lang = language.trim()
            require(lang.isNotEmpty() && !lang.equals("auto", ignoreCase = true)) {
                "M5 requires an explicit language (Auto unsupported)"
            }
            return "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>" +
                "<|speaker_start|>None<|speaker_end|><|lang_begin|>$lang<|lang_end|>$combined"
        }

        fun resolveVoice(voices: List<Voice>, speaker: String?): Voice {
            if (!speaker.isNullOrEmpty()) {
                voices.firstOrNull { it.name.equals(speaker, ignoreCase = true) }?.let { return it }
                if (voices.size == 1) return voices[0]
                throw IllegalArgumentException(
                    "unknown speaker: $speaker (available: ${voices.joinToString { it.name }})"
                )
            }
            if (voices.size == 1) return voices[0]
            throw IllegalArgumentException(
                "speaker required (available: ${voices.joinToString { it.name }})"
            )
        }

        fun parseVoices(jsonText: String): List<Voice> {
            val arr = JSONObject(jsonText).getJSONArray("voices")
            require(arr.length() >= 1) { "voices.json has no voices" }
            val out = ArrayList<Voice>(arr.length())
            for (i in 0 until arr.length()) {
                val v = arr.getJSONObject(i)
                val name = v.getString("name")
                val ref = v.getString("reference_text")
                require(ref.isNotBlank()) { "voice $name: empty reference_text" }
                val rows = v.getJSONArray("codes")
                require(rows.length() in 1..1000) { "voice $name: invalid frame count ${rows.length()}" }
                val codes = ArrayList<IntArray>(rows.length())
                for (r in 0 until rows.length()) {
                    val row = rows.getJSONArray(r)
                    require(row.length() == CODEBOOKS) { "voice $name frame $r: expected 16 codebooks" }
                    codes += IntArray(CODEBOOKS) { j ->
                        val value = row.getLong(j)
                        require(value in 0..2047) { "voice $name frame $r codebook $j out of range: $value" }
                        value.toInt()
                    }
                }
                out += Voice(name, ref, codes)
            }
            return out
        }

        /** Capabilities straight from the pack's voices.json (no ORT load). */
        fun capabilitiesFor(packDir: File): Capabilities {
            val voices = parseVoices(File(File(packDir, "upstream"), "voices.json").readText())
            return Capabilities(
                languages = DEFAULT_LANGUAGES,
                speakers = voices.map { it.name },
                modes = listOf("voice_clone"),
            )
        }

        private fun addedTokenId(tokenizerJson: JSONObject, content: String): Int? {
            val arr = tokenizerJson.optJSONArray("added_tokens") ?: return null
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                if (o.getString("content") == content) return o.getInt("id")
            }
            return null
        }
    }
}
