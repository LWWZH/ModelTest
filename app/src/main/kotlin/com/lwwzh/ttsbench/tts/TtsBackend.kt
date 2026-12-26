package com.lwwzh.ttsbench.tts

import java.io.File

/**
 * Generation parameters, frozen to the upstream / onnx-community defaults
 * (qwen3-tts inference.py generate() defaults). Recorded verbatim per run.
 */
data class GenerationParams(
    val maxNewTokens: Int = 2048,
    val doSample: Boolean = true,
    val topK: Int = 50,
    val topP: Double = 1.0,
    val temperature: Double = 0.9,
    val repetitionPenalty: Double = 1.05,
    val subDoSample: Boolean = true,
    val subTopK: Int = 50,
    val subTopP: Double = 1.0,
    val subTemperature: Double = 0.9,
    val seed: Long = 0L,
) {
    fun toJson(): org.json.JSONObject = org.json.JSONObject()
        .put("maxNewTokens", maxNewTokens)
        .put("doSample", doSample)
        .put("topK", topK)
        .put("topP", topP)
        .put("temperature", temperature)
        .put("repetitionPenalty", repetitionPenalty)
        .put("subDoSample", subDoSample)
        .put("subTopK", subTopK)
        .put("subTopP", subTopP)
        .put("subTemperature", subTemperature)
        .put("seed", seed)
}

/** One synthesis request (pure generation; clone modes are model-specific extras later). */
data class SynthRequest(
    val text: String,
    val language: String = "Auto",
    val speaker: String? = null,
    val instruct: String? = null,
    val params: GenerationParams = GenerationParams(),
)

/** Per-stage wall-clock timings (ms), filled by the adapter. */
data class StageTimings(
    var frontendMs: Long = 0,
    var prefillMs: Long = 0,
    var decodeMs: Long = 0,
    var vocoderMs: Long = 0,
    var totalMs: Long = 0,
    var firstFrameMs: Long? = null, // relative to synthesize() start
    var firstChunkMs: Long? = null, // first playable vocoder chunk
)

data class LoadResult(val loadMs: Long, val ortVersion: String)

data class Capabilities(
    val languages: List<String>,
    val speakers: List<String>,
    val modes: List<String>,
) {
    fun toJson(): org.json.JSONObject = org.json.JSONObject()
        .put("languages", org.json.JSONArray(languages))
        .put("speakers", org.json.JSONArray(speakers))
        .put("modes", org.json.JSONArray(modes))
}

/** A chunk of decoded audio emitted during synthesis (streaming implementations). */
data class AudioChunk(val samples: FloatArray, val sampleRate: Int)

data class SynthResult(
    val samples: FloatArray,
    val sampleRate: Int,
    val frames: Int,
    val timings: StageTimings,
)

/**
 * Minimal frozen adapter interface (spec Q4): capabilities + load + synthesize.
 * Adapters are compiled in and selected by pack manifest `type`; model-specific
 * internals (prompt assembly, fragmentation, stopping rules) stay inside.
 */
interface TtsBackend {
    /** Pack manifest type this adapter serves, e.g. "qwen3-tts-customvoice-onnx". */
    val type: String

    fun capabilities(packDir: File): Capabilities

    /** Load sessions for [precisionDir] inside [packDir]; [threads] = ORT intra-op threads. */
    fun load(packDir: File, precisionDir: String, threads: Int, log: (String) -> Unit): LoadResult

    /**
     * Full on-device pipeline: tokenize -> prompt assembly -> AR/flow decode ->
     * vocoder. [onChunk] receives each decoded audio chunk as it becomes
     * available (implementations without streaming emit one final chunk).
     */
    fun synthesize(
        request: SynthRequest,
        onChunk: (AudioChunk) -> Unit,
        onProgress: (framesDone: Int) -> Unit,
    ): SynthResult

    fun close()
}
