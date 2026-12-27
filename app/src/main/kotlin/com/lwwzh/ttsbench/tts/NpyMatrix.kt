package com.lwwzh.ttsbench.tts

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel

/**
 * Memory-mapped read-only FP32 C-order .npy matrix (port of upstream M5
 * Android NpyMatrix.java). Embeddings are hundreds of MB; mapping avoids
 * copying them into the Java heap. Pages fault in on first read, exactly
 * like the upstream demo's production shape.
 */
class NpyMatrix(path: File) : AutoCloseable {
    private val raf = RandomAccessFile(path, "r")
    private val data: FloatBuffer
    val rows: Int
    val columns: Int

    init {
        try {
            val magic = ByteArray(6)
            raf.readFully(magic)
            require(magic.contentEquals(byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte()))) {
                "invalid npy magic: ${path.name}"
            }
            val version = raf.readUnsignedByte()
            raf.readUnsignedByte() // minor
            val headerLength: Int = when (version) {
                1 -> raf.readUnsignedByte() or (raf.readUnsignedByte() shl 8)
                2, 3 -> Integer.reverseBytes(raf.readInt())
                else -> throw IllegalArgumentException("unsupported npy version $version: ${path.name}")
            }
            require(headerLength in 1..65536) { "invalid npy header length: ${path.name}" }
            val headerBytes = ByteArray(headerLength)
            raf.readFully(headerBytes)
            val header = String(headerBytes, Charsets.US_ASCII)
            val shape = Regex("'shape':\\s*\\((\\d+),\\s*(\\d+)\\)").find(header)
                ?: throw IllegalArgumentException("npy shape not found: ${path.name}")
            require(header.contains("'<f4'") && header.contains("'fortran_order': False")) {
                "need C-order FP32 npy: ${path.name} (header=$header)"
            }
            rows = shape.groupValues[1].toInt()
            columns = shape.groupValues[2].toInt()
            val offset = raf.filePointer
            val length = rows.toLong() * columns * 4L
            require(length > 0 && raf.length() == offset + length) {
                "npy size mismatch: ${path.name} rows=$rows cols=$columns fileBytes=${raf.length()} expected=${offset + length}"
            }
            data = raf.channel.map(FileChannel.MapMode.READ_ONLY, offset, length)
                .order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        } catch (t: Throwable) {
            try { raf.close() } catch (e: Exception) { }
            throw t
        }
    }

    fun copyRow(row: Int, target: FloatBuffer) {
        require(row in 0 until rows) { "token out of vocab range: $row (rows=$rows)" }
        val start = row * columns
        for (i in 0 until columns) target.put(data.get(start + i))
    }

    fun addRow(row: Int, target: FloatArray) {
        require(row in 0 until rows) { "audio token out of range: $row (rows=$rows)" }
        val start = row * columns
        for (i in 0 until columns) target[i] += data.get(start + i)
    }

    override fun close() {
        try { raf.close() } catch (e: Exception) { }
    }
}
