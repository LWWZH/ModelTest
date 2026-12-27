package com.lwwzh.ttsbench.tts

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

class M5AdapterTest {
    private fun voice(name: String, ref: String = "参考文本。", frames: Int = 2) =
        M5Adapter.Voice(name, ref, List(frames) { IntArray(16) { it } })

    @Test fun conditionedTextMatchesUpstreamTemplate() {
        val got = M5Adapter.buildConditionedText(" 猪携带该疾病。 ", " 你好。 ", "Chinese")
        assertEquals(
            "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>" +
                "<|speaker_start|>None<|speaker_end|><|lang_begin|>Chinese<|lang_end|>" +
                "猪携带该疾病。你好。",
            got,
        )
    }

    @Test fun conditionedTextRejectsControlTokensAndAuto() {
        try {
            M5Adapter.buildConditionedText("ref", "bad <|lang_begin|> text", "Chinese")
            fail("expected control-token rejection")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("control token"))
        }
        try {
            M5Adapter.buildConditionedText("ref", "hello", "Auto")
            fail("expected Auto rejection")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("explicit language"))
        }
    }

    @Test fun voiceResolutionSingleVoiceAcceptsAnyCorpusLabel() {
        val only = voice("ASLP default voice")
        // Shared Qwen corpus speakers (Vivian/Ryan) are not M5 voices.
        assertEquals(only, M5Adapter.resolveVoice(listOf(only), "Vivian"))
        assertEquals(only, M5Adapter.resolveVoice(listOf(only), null))
    }

    @Test fun voiceResolutionExactMatchAndMultiVoiceRules() {
        val a = voice("Alpha")
        val b = voice("Beta")
        assertEquals(b, M5Adapter.resolveVoice(listOf(a, b), "beta"))
        try {
            M5Adapter.resolveVoice(listOf(a, b), "Vivian")
            fail("expected unknown-speaker failure")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("Alpha"))
        }
        try {
            M5Adapter.resolveVoice(listOf(a, b), null)
            fail("expected speaker-required failure")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("speaker required"))
        }
    }

    @Test fun parseVoicesValidatesShapeAndRange() {
        val ok = """{"encoder_sha256":"x","voices":[{"name":"V","reference_text":"ref","codes":[[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,2047]]}]}"""
        val voices = M5Adapter.parseVoices(ok)
        assertEquals(1, voices.size)
        assertEquals(2047, voices[0].codes[0][15])

        val badRange = """{"voices":[{"name":"V","reference_text":"ref","codes":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2048]]}]}"""
        try {
            M5Adapter.parseVoices(badRange)
            fail("expected range failure")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("out of range"))
        }
        val badWidth = """{"voices":[{"name":"V","reference_text":"ref","codes":[[0,1,2]]}]}"""
        try {
            M5Adapter.parseVoices(badWidth)
            fail("expected width failure")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("16 codebooks"))
        }
    }

    @Test fun npyMatrixReadsSyntheticFile() {
        val values = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)
        val header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"
        // Preamble (10 bytes) + header must pad to a 64-byte boundary.
        val pad = (64 - (10 + header.length + 1) % 64) % 64
        val fullHeader = header + " ".repeat(pad) + "\n"
        val file = File.createTempFile("m5-npy-test", ".npy")
        try {
            val dataBytes = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asFloatBuffer().put(values) }.array()
            file.writeBytes(
                byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte(), 1, 0) +
                    byteArrayOf((fullHeader.length and 0xFF).toByte(), ((fullHeader.length shr 8) and 0xFF).toByte()) +
                    fullHeader.toByteArray(Charsets.US_ASCII) +
                    dataBytes
            )
            NpyMatrix(file).use { m ->
                assertEquals(2, m.rows)
                assertEquals(3, m.columns)
                val row = FloatBuffer.allocate(3)
                m.copyRow(1, row)
                assertArrayEquals(floatArrayOf(4f, 5f, 6f), row.array(), 0f)
                val acc = FloatArray(3)
                m.addRow(0, acc)
                m.addRow(1, acc)
                assertArrayEquals(floatArrayOf(5f, 7f, 9f), acc, 0f)
                try {
                    m.copyRow(2, FloatBuffer.allocate(3))
                    fail("expected out-of-range failure")
                } catch (e: IllegalArgumentException) {
                    assertTrue(e.message!!.contains("out of vocab"))
                }
            }
        } finally {
            file.delete()
        }
    }
}
