package com.lwwzh.ttsbench.tts

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.random.Random

/**
 * Qwen3-TTS CustomVoice adapter: Kotlin port of onnx-community inference.py
 * generate() (non-streaming prefill assembly + KV-cache AR loop), with the
 * fixed-25-frame tok_decoder driven incrementally so the first playable
 * chunk time (TTFA) is measurable. Pure generation only (text + speaker);
 * voice cloning is a Base-model feature and intentionally absent.
 */
class Qwen3Adapter : TtsBackend {
    override val type: String = TYPE

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessions = HashMap<String, OrtSession>()
    private var pastNames: List<String> = emptyList()
    private var config: JSONObject? = null
    private var tokenizer: BpeTokenizer? = null
    private var ortVersion: String = ""

    // graph slots
    private var textEmbed: OrtSession? = null
    private var codecEmbed: OrtSession? = null
    private var talkerCache: OrtSession? = null
    private var codePredictor: OrtSession? = null
    private var residualEmbed: OrtSession? = null
    private var tokDecoder: OrtSession? = null

    private fun cfg(): JSONObject = config ?: error("adapter not loaded")

    private fun talkerConfig(): JSONObject = cfg().getJSONObject("talker_config")

    override fun capabilities(packDir: File): Capabilities = capabilitiesFor(packDir)

    override fun load(
        packDir: File,
        threads: Int,
        log: (String) -> Unit,
    ): LoadResult {
        close()
        val t0 = System.nanoTime()
        config = JSONObject(File(packDir, "upstream/config.json").readText())
        tokenizer = BpeTokenizer.fromTokenizerJson(
            File(packDir, "upstream/tokenizer.json").readText()
        )

        val graphsDir = File(packDir, "graphs")
        val graphManifest = File(graphsDir, "manifest.json")
        val subModels = HashMap<String, String>()
        if (graphManifest.isFile) {
            val sm = JSONObject(graphManifest.readText()).optJSONObject("sub_models")
            if (sm != null) {
                val keys = sm.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    subModels[k] = sm.getJSONObject(k).getString("filename")
                }
            }
        }
        fun graphFile(name: String): File {
            val rel = subModels[name] ?: "$name.onnx"
            return File(graphsDir, rel)
        }

        val options = OrtSession.SessionOptions()
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        options.setIntraOpNumThreads(threads)

        fun open(name: String): OrtSession? {
            val f = graphFile(name)
            if (!f.isFile) {
                log("graph $name missing (${f.name}) - skipped")
                return null
            }
            val s = env.createSession(f.absolutePath, options)
            sessions[name] = s
            log("loaded $name <- ${f.name} inputs=${s.inputNames} outputs=${s.outputNames}")
            return s
        }

        try {
            textEmbed = open("text_embed")
            codecEmbed = open("codec_embed")
            talkerCache = open("talker_cache")
            codePredictor = open("code_predictor")
            residualEmbed = open("residual_embed")
            tokDecoder = open("tok_decoder")
        } finally {
            try { options.close() } catch (e: Exception) { }
        }
        if (listOf(textEmbed, codecEmbed, talkerCache, codePredictor, residualEmbed, tokDecoder)
                .any { it == null }
        ) {
            throw IllegalStateException("missing required Qwen3 graphs in ${graphsDir.absolutePath}")
        }

        // KV-cache input ordering: drop the 3 known non-past inputs, then sort
        // by (layer, k-before-v) to recover the flattened
        // [layer0_k, layer0_v, layer1_k, ...] order the Python driver gets
        // from get_inputs(). Exported names are past_kv (=layer0 k, no suffix),
        // past_kv_0_1 (layer0 v), past_kv_1_0 (layer1 k), past_kv_1_1, ...
        val known = setOf("inputs_embeds", "position_ids", "attention_mask")
        pastNames = talkerCache!!.inputNames.filter { it !in known }.sortedWith(
            compareBy<String>(
                { pastOrderKey(it).first },
                { pastOrderKey(it).second },
                { it },
            )
        )
        log("talker_cache past tensors: ${pastNames.size} first=${pastNames.firstOrNull()}")

        ortVersion = try {
            env.version
        } catch (e: Exception) {
            "unknown"
        }
        val loadMs = (System.nanoTime() - t0) / 1_000_000
        log("Qwen3Adapter loaded in ${loadMs}ms threads=$threads ort=$ortVersion")
        return LoadResult(loadMs, ortVersion)
    }

    override fun close() {
        sessions.values.forEach { try { it.close() } catch (e: Exception) { } }
        sessions.clear()
        textEmbed = null; codecEmbed = null; talkerCache = null
        codePredictor = null; residualEmbed = null; tokDecoder = null
        config = null
        tokenizer = null
        pastNames = emptyList()
    }

    private fun layerIndexOf(name: String): Int {
        val nums = Regex("\\d+").findAll(name).map { it.value.toInt() }.toList()
        return nums.firstOrNull() ?: Int.MAX_VALUE
    }

    private fun isValueName(name: String): Boolean {
        val lower = name.lowercase()
        return lower.contains("value") || lower.endsWith(".v") || lower.contains("_v") ||
            lower.contains(".1")
    }

    /** (layer, 0=key/1=value) for a past-KV tensor name; see load(). */
    private fun pastOrderKey(name: String): Pair<Int, Int> {
        if (name.startsWith("past_kv")) {
            val nums = Regex("\\d+").findAll(name.removePrefix("past_kv"))
                .map { it.value.toInt() }.toList()
            return when (nums.size) {
                0 -> 0 to 0 // "past_kv" = layer 0 key (no suffix in this export)
                1 -> nums[0] to 0
                else -> nums[0] to nums[1]
            }
        }
        return layerIndexOf(name) to if (isValueName(name)) 1 else 0
    }

    // ── tensor helpers ────────────────────────────────────────────────────────

    private fun tensorInfo(session: OrtSession, input: String): TensorInfo =
        session.inputInfo[input]!!.info as TensorInfo

    private fun makeTensor(
        session: OrtSession,
        input: String,
        floats: FloatArray? = null,
        longs: LongArray? = null,
        shape: LongArray,
    ): OnnxTensor {
        return when {
            longs != null -> OnnxTensor.createTensor(env, LongBuffer.wrap(longs), shape)
            floats != null -> {
                val type = tensorInfo(session, input).type
                when (type) {
                    OnnxJavaType.FLOAT16 -> {
                        val bb = ByteBuffer.allocate(floats.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                        for (v in floats) bb.putShort(floatToHalfBits(v).toShort())
                        bb.flip()
                        OnnxTensor.createTensor(env, bb, shape, OnnxJavaType.FLOAT16)
                    }
                    OnnxJavaType.BFLOAT16 -> {
                        val bb = ByteBuffer.allocate(floats.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                        for (v in floats) bb.putShort((java.lang.Float.floatToRawIntBits(v) ushr 16).toShort())
                        bb.flip()
                        OnnxTensor.createTensor(env, bb, shape, OnnxJavaType.BFLOAT16)
                    }
                    else -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), shape)
                }
            }
            else -> error("no values")
        }
    }

    private fun emptyPastTensor(name: String): OnnxTensor =
        makeTensor(talkerCache!!, name, floats = FloatArray(0), shape = longArrayOf(1, 8, 0, 128))

    /** Read any float-typed output tensor into a FloatArray (+shape). */
    private fun readFloats(tensor: OnnxTensor): Pair<FloatArray, LongArray> {
        val info = tensor.info as TensorInfo
        val values: FloatArray = when (info.type) {
            OnnxJavaType.FLOAT -> {
                val fb = tensor.floatBuffer
                val arr = FloatArray(fb.remaining())
                fb.get(arr)
                arr
            }
            OnnxJavaType.FLOAT16 -> read16(tensor) { halfBitsToFloat(it) }
            OnnxJavaType.BFLOAT16 -> read16(tensor) { bits -> Float.fromBits(bits shl 16) }
            else -> throw IllegalStateException("unsupported output dtype ${info.type}")
        }
        return values to info.shape
    }

    private inline fun read16(tensor: OnnxTensor, convert: (Int) -> Float): FloatArray {
        val bb = tensor.byteBuffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val n = bb.remaining() / 2
        return FloatArray(n) { i -> convert(bb.getShort(i * 2).toInt() and 0xFFFF) }
    }

    private fun run(
        session: OrtSession,
        inputs: Map<String, OnnxTensor>,
    ): List<Pair<FloatArray, LongArray>> {
        try {
            session.run(inputs).use { result ->
                val out = ArrayList<Pair<FloatArray, LongArray>>()
                // OrtSession.Result iterates Map.Entry in 1.29 - use index access.
                for (i in 0 until result.size()) {
                    out += readFloats(result.get(i) as OnnxTensor)
                }
                return out
            }
        } finally {
            // Caller owns input tensors in the Java API; outputs are copied out above.
            inputs.values.forEach { try { it.close() } catch (e: Exception) { } }
        }
    }

    private fun floatToHalfBits(v: Float): Int {
        if (v.isNaN()) return 0x7e00
        val bits = java.lang.Float.floatToRawIntBits(v)
        val sign = (bits ushr 16) and 0x8000
        var exp = ((bits ushr 23) and 0xFF) - 112
        var frac = bits and 0x7FFFFF
        return when {
            exp >= 31 -> sign or 0x7C00
            exp <= 0 -> {
                if (exp < -10) sign
                else {
                    frac = (frac or 0x800000) ushr (14 - exp)
                    val half = sign or (frac ushr 13) + ((frac ushr 12) and 1)
                    half
                }
            }
            else -> sign or (exp shl 10) or (frac ushr 13)
        }
    }

    private fun halfBitsToFloat(h: Int): Float {
        val sign = (h and 0x8000) shl 16
        val exp = (h ushr 10) and 0x1F
        val frac = h and 0x3FF
        val bits = when (exp) {
            0 -> if (frac == 0) sign else {
                // subnormal half -> normalize
                var e = -14
                var f = frac
                while ((f and 0x400) == 0) {
                    f = f shl 1
                    e--
                }
                sign or ((e + 127) shl 23) or ((f and 0x3FF) shl 13)
            }
            31 -> sign or (0xFF shl 23) or (frac shl 13)
            else -> sign or ((exp - 15 + 127) shl 23) or (frac shl 13)
        }
        return Float.fromBits(bits)
    }

    // ── small float-matrix helpers ([1,T,H] flattened row-major) ─────────────

    private fun rows(flat: FloatArray, h: Int, from: Int, until: Int): FloatArray =
        flat.copyOfRange(from * h, until * h)

    private fun concat(parts: List<FloatArray>): FloatArray {
        var total = 0
        for (p in parts) total += p.size
        val out = FloatArray(total)
        var off = 0
        for (p in parts) {
            p.copyInto(out, off)
            off += p.size
        }
        return out
    }

    private fun addInto(a: FloatArray, b: FloatArray): FloatArray {
        require(a.size == b.size)
        return FloatArray(a.size) { a[it] + b[it] }
    }

    private fun repeatRows(row: FloatArray, times: Int): FloatArray {
        val out = FloatArray(row.size * times)
        for (i in 0 until times) row.copyInto(out, i * row.size)
        return out
    }

    /** Shared [1,T] -> [1,T,H] embedding-graph call (text/codec/residual). */
    private fun embed(session: OrtSession, inputName: String, ids: IntArray): Pair<FloatArray, Int> {
        val tensor = makeTensor(
            session, inputName,
            longs = ids.map { it.toLong() }.toLongArray(),
            shape = longArrayOf(1, ids.size.toLong()),
        )
        val (vals, shape) = run(session, mapOf(inputName to tensor)).first()
        val h = if (shape.size == 3) shape[2].toInt() else vals.size / maxOf(1, ids.size)
        return vals to h
    }

    private fun embedText(ids: IntArray): Pair<FloatArray, Int> = embed(textEmbed!!, "text_ids", ids)

    private fun embedCodec(ids: IntArray): Pair<FloatArray, Int> = embed(codecEmbed!!, "codec_ids", ids)

    private fun stepEmbed(codes16: IntArray): FloatArray =
        embed(residualEmbed!!, "codec_ids", codes16).first

    // ── synthesis ─────────────────────────────────────────────────────────────

    override fun synthesize(
        request: SynthRequest,
        onProgress: (framesDone: Int) -> Unit,
    ): SynthResult {
        val cfgRoot = cfg()
        val talkerCfg = talkerConfig()
        val tok = tokenizer ?: error("tokenizer not loaded")
        val p = request.params
        val timings = StageTimings()
        val tStart = System.nanoTime()

        fun nanoMs(from: Long): Long = (System.nanoTime() - from) / 1_000_000

        // frontend: tokenize + prompt assembly (embed graphs included)
        val tFront = System.nanoTime()
        val ttsBos = cfgRoot.getInt("tts_bos_token_id")
        val ttsEos = cfgRoot.getInt("tts_eos_token_id")
        val ttsPad = cfgRoot.getInt("tts_pad_token_id")
        val codecEos = talkerCfg.getInt("codec_eos_token_id")
        val codecPad = talkerCfg.getInt("codec_pad_id")
        val codecBos = talkerCfg.getInt("codec_bos_id")
        val vocab = talkerCfg.getInt("vocab_size")

        val assistant = "<|im_start|>assistant\n${request.text}<|im_end|>\n<|im_start|>assistant\n"
        val inputIds = tok.encode(assistant)
        require(inputIds.size >= 9) { "text tokenized too short for the assistant template" }

        val (specialEmbeds, h) = embedText(intArrayOf(ttsBos, ttsEos, ttsPad))
        val bosE = rows(specialEmbeds, h, 0, 1)
        val eosE = rows(specialEmbeds, h, 1, 2)
        val padE = rows(specialEmbeds, h, 2, 3)

        val langKey = request.language.lowercase()
        val langMap = talkerCfg.optJSONObject("codec_language_id")
        val languageId: Int? = if (langKey != "auto" && langMap != null && langMap.has(langKey)) {
            langMap.getInt(langKey)
        } else null
        val codecPrefill = if (languageId == null) {
            intArrayOf(talkerCfg.getInt("codec_nothink_id"), talkerCfg.getInt("codec_think_bos_id"), talkerCfg.getInt("codec_think_eos_id"))
        } else {
            intArrayOf(talkerCfg.getInt("codec_think_id"), talkerCfg.getInt("codec_think_bos_id"), languageId, talkerCfg.getInt("codec_think_eos_id"))
        }
        val (codec0, _) = embedCodec(codecPrefill)
        val (codec1, _) = embedCodec(intArrayOf(codecPad, codecBos))

        var speakerIds: IntArray? = null
        val speaker = request.speaker
        if (!speaker.isNullOrEmpty()) {
            val spkMap = talkerCfg.optJSONObject("spk_id") ?: error("config has no spk_id table")
            require(spkMap.has(speaker.lowercase())) { "unknown speaker: $speaker" }
            speakerIds = intArrayOf(spkMap.getInt(speaker.lowercase()))
        }
        val codecInput: FloatArray = if (speakerIds != null) {
            val (spkE, _) = embedCodec(speakerIds)
            concat(listOf(codec0, spkE, codec1))
        } else {
            concat(listOf(codec0, codec1))
        }
        val codecInLen = codecInput.size / h

        val (role, _) = embedText(inputIds.sliceArray(0 until 3))
        val padBlockMinus = repeatRows(padE, codecInLen - 2)
        val padBlock = concat(listOf(padBlockMinus, bosE))
        val headSegment = addInto(padBlock, rows(codecInput, h, 0, codecInLen - 1))
        var talkerIn = concat(listOf(role, headSegment))

        val bodyIds = inputIds.sliceArray(3 until inputIds.size - 5)
        val ltext = bodyIds.size
        val (textBody, _) = embedText(bodyIds)
        val block1a = concat(listOf(textBody, eosE))
        val (padCodecEmb, _) = embedCodec(IntArray(ltext + 1) { codecPad })
        val block1 = addInto(block1a, padCodecEmb)
        val (bosCodecEmb, _) = embedCodec(intArrayOf(codecBos))
        val block2 = addInto(padE, bosCodecEmb)
        talkerIn = concat(listOf(talkerIn, block1, block2))

        val trailing = padE.copyOf() // [H]
        timings.frontendMs = nanoMs(tFront)

        // prefill
        val tPrefill = System.nanoTime()
        var past: List<OnnxTensor> = pastNames.map { emptyPastTensor(it) }
        val t0Len = talkerIn.size / h
        // KV tensors need special handling: run() closes its result (freeing
        // them), so the cached loop uses talkerCacheStepRaw which keeps the
        // present tensors alive until the caller closes them.
        val initialPast = past
        val (logits0, hidden0, pastAfter0) = talkerCacheStepRaw(
            talkerIn, t0Len, h,
            LongArray(3 * t0Len) { idx -> (idx % t0Len).toLong() },
            t0Len,
            initialPast,
        )
        initialPast.forEach { try { it.close() } catch (e: Exception) { } }
        past = pastAfter0
        timings.prefillMs = nanoMs(tPrefill)
        var logits = logits0
        var hidden = hidden0
        var total = t0Len

        val rng = Random(p.seed)
        val suppress = Sampling.suppressIndices(vocab, codecEos)
        val allCodes = ArrayList<IntArray>()
        val prevFirst = ArrayList<Int>()
        val decodedSamples = ArrayList<FloatArray>()
        var vocoderMs = 0L
        var decodedUpToFrame = 0

        fun decodeChunk(frameStart: Int, frameCount: Int, isTail: Boolean) {
            val codesChunk = IntArray(DEC_FRAMES * 16)
            val real = minOf(frameCount, DEC_FRAMES)
            for (f in 0 until real) {
                allCodes[frameStart + f].copyInto(codesChunk, f * 16)
            }
            if (isTail && real < DEC_FRAMES && real > 0) {
                for (f in real until DEC_FRAMES) {
                    allCodes[frameStart + (f % real)].copyInto(codesChunk, f * 16)
                }
            }
            val tDec = System.nanoTime()
            val out = run(
                tokDecoder!!,
                mapOf("audio_codes" to makeTensor(tokDecoder!!, "audio_codes", longs = codesChunk.map { it.toLong() }.toLongArray(), shape = longArrayOf(1, DEC_FRAMES.toLong(), 16))),
            ).first()
            vocoderMs += nanoMs(tDec)
            var samples = out.first
            if (isTail && real in 1 until DEC_FRAMES) {
                val keep = Math.round(samples.size * real / DEC_FRAMES.toDouble()).toInt()
                samples = samples.copyOf(minOf(keep, samples.size))
            }
            if (timings.firstChunkMs == null) {
                timings.firstChunkMs = nanoMs(tStart)
            }
            decodedSamples += samples
        }

        try {
        for (step in 0 until p.maxNewTokens) {
            val firstVocab = if (logits.second.size == 3) logits.second[2].toInt() else vocab
            val firstRow = DoubleArray(firstVocab) { i ->
                logits.first[(logits.first.size - firstVocab) + i].toDouble()
            }
            Sampling.applySuppression(firstRow, suppress)
            Sampling.applyRepetitionPenalty(firstRow, prevFirst, p.repetitionPenalty)
            val code0 = Sampling.sample(firstRow, p.doSample, p.topK, p.topP, p.temperature, rng)
            if (code0 == codecEos) break
            prevFirst += code0

            val talkerHiddenRow = rows(hidden.first, h, hidden.first.size / h - 1, hidden.first.size / h)
            val codes16 = IntArray(16)
            codes16[0] = code0
            for (j in 1 until 16) {
                val predictorLogits = run(
                    codePredictor!!,
                    mapOf(
                        "talker_hidden" to makeTensor(codePredictor!!, "talker_hidden", floats = talkerHiddenRow, shape = longArrayOf(1, h.toLong())),
                        "codec_ids" to makeTensor(codePredictor!!, "codec_ids", longs = codes16.map { it.toLong() }.toLongArray(), shape = longArrayOf(1, 16)),
                    ),
                ).first()
                val predictorVocab = if (predictorLogits.second.size == 3) predictorLogits.second[2].toInt() else 2048
                val row = DoubleArray(predictorVocab) { i -> predictorLogits.first[(j - 1) * predictorVocab + i].toDouble() }
                codes16[j] = Sampling.sample(row, p.subDoSample, p.subTopK, p.subTopP, p.subTemperature, rng)
            }
            allCodes += codes16
            if (timings.firstFrameMs == null) timings.firstFrameMs = nanoMs(tStart)
            onProgress(allCodes.size)

            // incremental vocoder: decode each complete DEC_FRAMES chunk now
            while (allCodes.size - decodedUpToFrame >= DEC_FRAMES) {
                decodeChunk(decodedUpToFrame, DEC_FRAMES, isTail = false)
                decodedUpToFrame += DEC_FRAMES
            }

            val nxt = addInto(stepEmbed(codes16), trailing)
            val positions = longArrayOf(total.toLong(), total.toLong(), total.toLong())
            val (nextLogits, nextHidden, nextPast) =
                talkerCacheStepRaw(nxt, 1, h, positions, total + 1, past)
            // close previous past tensors now that they are consumed
            past.forEach { try { it.close() } catch (e: Exception) { } }
            past = nextPast
            logits = nextLogits
            hidden = nextHidden
            total += 1
        }

        // tail chunk (repeat-padded, trimmed) if frames remain undecoded
        val remaining = allCodes.size - decodedUpToFrame
        if (remaining > 0) {
            decodeChunk(decodedUpToFrame, remaining, isTail = true)
            decodedUpToFrame = allCodes.size
        }
        } finally {
            past.forEach { try { it.close() } catch (e: Exception) { } }
        }

        timings.vocoderMs = vocoderMs
        timings.totalMs = nanoMs(tStart)
        timings.decodeMs = (timings.totalMs - timings.frontendMs - timings.prefillMs - vocoderMs)
            .coerceAtLeast(0)

        var totalSamples = 0
        for (s in decodedSamples) totalSamples += s.size
        val all = FloatArray(totalSamples)
        var off = 0
        for (s in decodedSamples) {
            s.copyInto(all, off)
            off += s.size
        }
        return SynthResult(all, SAMPLE_RATE, allCodes.size, timings)
    }

    /**
     * KV-cache step that keeps `present` tensors alive: unlike run(), this does
     * NOT close the OrtSession.Result, so returned KV tensors stay valid until
     * the caller closes them after the next step. Logits/hidden are copied out
     * as float arrays; keeping the result wrapper open intentionally leaks the
     * wrapper object (not native memory) - the tensors are closed explicitly.
     */
    private fun talkerCacheStepRaw(
        embeds: FloatArray,
        tLen: Int,
        h: Int,
        positions: LongArray,
        maskLen: Int,
        pastIn: List<OnnxTensor>,
    ): Triple<Pair<FloatArray, LongArray>, Pair<FloatArray, LongArray>, List<OnnxTensor>> {
        val inputs = HashMap<String, OnnxTensor>()
        inputs["inputs_embeds"] = makeTensor(talkerCache!!, "inputs_embeds", floats = embeds, shape = longArrayOf(1, tLen.toLong(), h.toLong()))
        inputs["position_ids"] = makeTensor(talkerCache!!, "position_ids", longs = positions, shape = longArrayOf(3, 1, tLen.toLong()))
        inputs["attention_mask"] = makeTensor(
            talkerCache!!, "attention_mask",
            longs = LongArray(maskLen) { 1L }, shape = longArrayOf(1, maskLen.toLong()),
        )
        pastIn.forEachIndexed { i, tensor -> inputs[pastNames[i]] = tensor }
        val createdInputs = listOfNotNull(
            inputs["inputs_embeds"], inputs["position_ids"], inputs["attention_mask"]
        )
        try {
            val result = talkerCache!!.run(inputs)
            // Copy logits/hidden out (then close those two tensors), keep KV tensors.
            val logitsTensor = result.get(0) as OnnxTensor
            val hiddenTensor = result.get(1) as OnnxTensor
            val logits = readFloats(logitsTensor)
            val hidden = readFloats(hiddenTensor)
            try { logitsTensor.close() } catch (e: Exception) { }
            try { hiddenTensor.close() } catch (e: Exception) { }
            val present = ArrayList<OnnxTensor>()
            for (i in 2 until result.size()) {
                present += result.get(i) as OnnxTensor
            }
            // Intentionally do not close `result`: closing frees present KV tensors.
            // The OnnxTensor objects themselves are closed by the caller when consumed.
            return Triple(logits, hidden, present)
        } finally {
            // Close only the freshly-created inputs; pastIn tensors stay caller-owned.
            createdInputs.forEach { try { it.close() } catch (e: Exception) { } }
        }
    }

    companion object {
        const val TYPE = "qwen3-tts-customvoice-onnx"
        const val SAMPLE_RATE = 24000
        const val DEC_FRAMES = 25

        /** Curated UI defaults (order matters: first entries are the defaults). */
        val DEFAULT_SPEAKERS = listOf(
            "Vivian", "Serena", "Uncle_Fu", "Ryan", "Aiden", "Eric", "Dylan", "Ono_Anna", "Sohee"
        )
        val DEFAULT_LANGUAGES = listOf("Chinese", "English", "Auto")

        /**
         * Read capabilities straight from the pack's config.json without loading
         * ORT sessions (UI spinner population). The authoritative validity check
         * still happens in synthesize() against the same tables.
         */
        fun capabilitiesFor(packDir: File): Capabilities {
            val root = JSONObject(File(packDir, "upstream/config.json").readText())
            val talker = root.getJSONObject("talker_config")
            fun keys(obj: JSONObject?): List<String> {
                if (obj == null) return emptyList()
                val out = ArrayList<String>()
                val it = obj.keys()
                while (it.hasNext()) out += it.next()
                return out.sorted()
            }
            return Capabilities(
                languages = keys(talker.optJSONObject("codec_language_id")),
                speakers = keys(talker.optJSONObject("spk_id")),
                modes = listOf("custom_voice"),
            )
        }
    }
}

