# Changelog

All notable improvements and fixes to **BARQ** are documented in this file.

## [2026-12-02]

### Added
- **Lossless Pre-Filtered Container (`TPF2`):** Added `cpp/include/tashkeel/tash_prefilter.hpp` (`TASH_COMP_DEFLATE_PF = 2`) featuring columnar Structure-of-Arrays (SoA) layout, delta-encoded Dual-FST and core-bigram keys, sparse word-ID mapping, and on-load reconstruction of derived offsets and popcount superblocks with full IEEE CRC-32 (`0x1F0F799B`) verification and zero external runtime dependencies.
- **Native Batch C API:** Added `barq_diacritize_batch` / `tashkeel_diacritize_batch` and integrated them into `python/tashkeel_py.py::diacritize_lines`.
- **Overlay Lexicon Coverage:** Added `+4,361` entries to the overlay FST (bringing total indexed vocabulary from `350,726` to `355,087` words across Classical Arabic, MSA, and technical terms).

### Improved
- **Model Footprint:** Shrank `models/barq.tash` by **`21.8%`** (`6.72 MB` -> **`5.26 MB`**, `5,513,928` bytes) bit-identically with zero accuracy change.
- **Accuracy (zero regressions across all benchmarks):**
  - **Unified 5-Set (`156,857` words):** DER `3.973%` -> **`3.882%`**, WER `13.837%` -> **`13.517%`**, I'rab error `6.287%` -> **`6.011%`**.
  - **Unified 6-Set (`200,509` words):** DER `4.150%` -> **`4.064%`**, WER `14.032%` -> **`13.739%`**, I'rab error `5.932%` -> **`5.677%`**.
  - **I'rab Gold Test (`18,912` words, MSA + Tech):** DER `3.208%` -> **`2.798%`**, WER `12.442%` -> **`11.210%`**, I'rab error `3.823%` -> **`3.395%`** (Tech subset DER `3.313%` -> **`2.765%`**).
- **CPU Throughput:** Replaced the AVX2 INT8 GEMM kernel with a zero-spill `2 × 4` tile and vectorized 4-row horizontal reduction (`hsum4_epi32`), added 4-row tiling on ARM64 NEON, and switched `Diacritizer::diacritize_lines` to dynamic atomic work-stealing — reaching **`167,816` words/s** (`8T` CLI, 534K corpus), **`157,764` words/s** (`8T` CLI, mixed Arabic), and **`158,050` words/s** (`8T` Python) with `65–80 ms` load time.
- **Cross-Platform Builds:** Rebuilt and verified Windows Hardware-PGO AVX2, Linux (`x86-64-v3 -O3 -flto`), and Android NDK r27c (`arm64-v8a`, `armeabi-v7a`, `x86_64`, 16 KB page-aligned, `c++_static`, 9 JNI symbols).

### Fixed
- Disallowed tanween on definite `الـ`-prefixed nouns and hardened grammatical invariants (`0` violations).
- Refined VSO clause tracking for Form I and geminate past verbs, direct-object protection, diptote (*mamnu' min al-sarf*) handling (`آخَرَ`, classical proper diptotes, `الآنَ`), construct-state (*idafa*) and vocative (*nida'*) case endings, `إنّ` pronoun/tanween behavior, kunya and `-wayh` guards, and Form II/IV imperfect and passive verb disambiguation.
- Corrected high-frequency technical and modern lexical priors (`وِينْدُوز`, `أَنْدْرُويْد`, `مَلَفَّات`/`الْمَلَفَّات`, `الْإِلِكْتِرُونِيّ`).
- Updated `tests/test_barq.py` for seamless Windows/Linux CLI discovery and `TPF2` container validation.

## [2026-11-28] — Initial Release
- Initial public release of BARQ (`350,726` indexed words, `LightningBiIrab` quantized neural model, `6.72 MB` `models/barq.tash`, prebuilt Linux/Windows/Android binaries, Python/Java/C/C++17 APIs, architecture documentation, and C/Python test suites).
