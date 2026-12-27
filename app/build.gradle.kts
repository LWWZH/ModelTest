plugins {
    id("com.android.application")
}

android {
    namespace = "com.lwwzh.ttsbench"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.lwwzh.ttsbench"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "0.1.0"
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation("androidx.activity:activity:1.9.3")
    implementation("androidx.core:core:1.13.1")
    implementation("androidx.documentfile:documentfile:1.0.1")
    // Same ORT pin as MicMask production; only the CPU EP is used in ttsbench.
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0") {
        exclude(group = "com.qualcomm.qti")
    }
    testImplementation("junit:junit:4.13.2")
    // Real org.json on the JVM so pure-logic unit tests exercise the same code
    // paths as the device (android.jar stubs would throw "not mocked").
    testImplementation("org.json:json:20250517")
}

tasks.withType<Test> {
    // Optional: point at a downloaded Qwen tokenizer.json for the full-vocab
    // BPE parity test (skipped when absent). -PqwenTokenizerJson=<path>
    val tokPath = providers.gradleProperty("qwenTokenizerJson").orNull
        ?: System.getenv("QWEN_TOKENIZER_JSON")
    if (tokPath != null) {
        systemProperty("qwenTokenizerJson", tokPath)
    }
    // Same opt-in full-vocab parity gate for the M5 tokenizer.
    val m5TokPath = providers.gradleProperty("m5TokenizerJson").orNull
        ?: System.getenv("M5_TOKENIZER_JSON")
    if (m5TokPath != null) {
        systemProperty("m5TokenizerJson", m5TokPath)
    }
}
