package com.lwwzh.ttsbench.bench

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

/** One file entry of a model pack manifest (sha256 + exact size). */
data class PackFile(val path: String, val size: Long, val sha256: String)

/**
 * Pack manifest.json written by tools/make_pack.py. The app trusts nothing
 * about a pack directory until this verifies (size + sha256 per file).
 */
data class PackManifest(
    val type: String,
    val sourceRepo: String,
    val sourceRevision: String,
    val precisionDir: String,
    val license: String,
    val files: List<PackFile>,
    val upstreamRepo: String = "",
    val upstreamRevision: String = "",
) {
    fun toJson(): JSONObject {
        val arr = JSONArray()
        files.forEach { f ->
            arr.put(
                JSONObject()
                    .put("path", f.path)
                    .put("size", f.size)
                    .put("sha256", f.sha256)
            )
        }
        return JSONObject()
            .put("version", 1)
            .put("type", type)
            .put("sourceRepo", sourceRepo)
            .put("sourceRevision", sourceRevision)
            .put("precisionDir", precisionDir)
            .put("license", license)
            .put("upstreamRepo", upstreamRepo)
            .put("upstreamRevision", upstreamRevision)
            .put("files", arr)
    }

    companion object {
        fun fromJson(jsonText: String): PackManifest {
            val o = JSONObject(jsonText)
            val arr = o.getJSONArray("files")
            val files = ArrayList<PackFile>(arr.length())
            for (i in 0 until arr.length()) {
                val f = arr.getJSONObject(i)
                files += PackFile(
                    path = f.getString("path"),
                    size = f.getLong("size"),
                    sha256 = f.getString("sha256"),
                )
            }
            return PackManifest(
                type = o.getString("type"),
                sourceRepo = o.optString("sourceRepo", ""),
                sourceRevision = o.optString("sourceRevision", ""),
                precisionDir = o.getString("precisionDir"),
                license = o.optString("license", ""),
                files = files,
                upstreamRepo = o.optString("upstreamRepo", ""),
                upstreamRevision = o.optString("upstreamRevision", ""),
            )
        }
    }
}

data class VerifyResult(
    val ok: Boolean,
    val missing: List<String>,
    val mismatched: List<String>,
) {
    val summary: String
        get() = if (ok) "verified" else "missing=$missing mismatched=$mismatched"
}

/** A discovered pack directory under packs/. */
data class PackInfo(
    val name: String,
    val dir: File,
    val manifest: PackManifest?,
    val totalBytes: Long,
    /** Non-null when manifest.json exists but failed to parse (vs missing). */
    val manifestError: String? = null,
) {
    val type: String get() = manifest?.type ?: "unknown"
    val precisionDir: String get() = manifest?.precisionDir ?: name
    val isInt4: Boolean get() = precisionDir.contains("int4", ignoreCase = true)

    fun verify(): VerifyResult {
        val m = manifest ?: return VerifyResult(false, listOf("<manifest.json>"), emptyList())
        val missing = ArrayList<String>()
        val mismatched = ArrayList<String>()
        for (f in m.files) {
            val file = File(dir, f.path)
            if (!file.isFile) {
                missing += f.path
                continue
            }
            if (file.length() != f.size || sha256Hex(file) != f.sha256.lowercase()) {
                mismatched += f.path
            }
        }
        return VerifyResult(missing.isEmpty() && mismatched.isEmpty(), missing, mismatched)
    }

    companion object {
        fun sha256Hex(file: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(1024 * 1024)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
    }
}

object PackStore {
    /**
     * Scan several packs roots (external first, then internal filesDir fallback:
     * adb-push delivery to external Android/data dirs is blocked by FUSE uid
     * isolation on modern Android, while run-as copies into internal storage
     * work - same preference order as MicMask's TtsAssetStore).
     * Dedupes by pack name, earlier roots win.
     */
    fun scanAll(roots: List<File>): List<PackInfo> {
        val byName = LinkedHashMap<String, PackInfo>()
        for (root in roots) {
            for (info in scan(root)) {
                if (info.name !in byName) byName[info.name] = info
            }
        }
        return byName.values.toList()
    }

    /** packsRoot/<packName>/manifest.json ; model files may nest below it. */
    fun scan(packsRoot: File): List<PackInfo> {
        if (!packsRoot.isDirectory) return emptyList()
        val out = ArrayList<PackInfo>()
        packsRoot.listFiles()?.sortedBy { it.name }?.forEach { dir ->
            if (!dir.isDirectory) return@forEach
            val mf = File(dir, "manifest.json")
            var manifest: PackManifest? = null
            var manifestError: String? = null
            if (mf.isFile) {
                try {
                    manifest = PackManifest.fromJson(mf.readText(Charsets.UTF_8))
                } catch (e: Exception) {
                    manifestError = e.toString()
                }
            }
            out += PackInfo(
                name = dir.name,
                dir = dir,
                manifest = manifest,
                totalBytes = Storage.dirSize(dir),
                manifestError = manifestError,
            )
        }
        return out
    }
}

object Storage {
    fun dirSize(file: File): Long {
        if (!file.exists()) return 0L
        if (file.isFile) return file.length()
        var total = 0L
        file.walkTopDown().forEach { if (it.isFile) total += it.length() }
        return total
    }

    fun humanBytes(bytes: Long): String {
        if (bytes < 1024) return "$bytes B"
        val units = arrayOf("KiB", "MiB", "GiB")
        var v = bytes.toDouble()
        var u = -1
        while (v >= 1024 && u < units.lastIndex) {
            v /= 1024.0
            u++
        }
        return "%.1f %s".format(v, units[u])
    }
}
