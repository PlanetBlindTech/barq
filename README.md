# BARQ

BARQ is a fast Arabic diacritization (Tashkeel) library developed by [PlanetBlindTech](https://github.com/PlanetBlindTech) with assistance from [Riad Assoum](https://github.com/riadassoum) for screen readers and Arabic TTS pipelines.

It combines a statistical and morphological decoder with a quantized neural model (`LightningBiIrab`) in a single 5.26 MB model file (`models/barq.tash`).

## Highlights

- **High speed:** Sustains 56K–62K words/s on a single thread and over 155K words/s multi-threaded, with ~65–80 ms model load time.
- **Compact model:** Ships as a single model (`models/barq.tash`) covering 355,087 indexed words plus OOV and morphological analysis.
- **Cross-platform:** Prebuilt binaries and wrappers for Linux, Windows, Android, Python, and C/C++.

## Usage

Run commands from the repository root.

### CLI

Linux:

```bash
./linux/barq ./models/barq.tash --text "تعمل مكتبة برق على تشكيل النصوص العربية بدقة عالية."
./linux/barq ./models/barq.tash --file input.txt --out output.txt --threads 4
echo "مرحبا بكم في مكتبة برق" | ./linux/barq ./models/barq.tash
./linux/barq ./models/barq.tash --bench input.txt --iters 10 --threads 4
```

Windows:

```powershell
.\windows\barq.exe .\models\barq.tash --text "تعمل مكتبة برق على تشكيل النصوص العربية بدقة عالية."
.\windows\barq.exe .\models\barq.tash --file input.txt --out output.txt --threads 4
.\windows\barq.exe .\models\barq.tash --bench input.txt --iters 10 --threads 8
```

Pass `--threads 0` to use all available CPU cores.

### Python

```python
import sys
sys.path.insert(0, "python")
from tashkeel_py import TashkeelEngine

engine = TashkeelEngine("models/barq.tash")
print(engine.diacritize("أعلنت الشركة عن إطلاق تحديثات نظام التشغيل الجديدة."))
results = engine.diacritize_lines(["الجملة الأولى", "الجملة الثانية"], threads=4)
```

### Android

Copy `android/jniLibs/{arm64-v8a,armeabi-v7a,x86_64}/libbarq.so` to `app/src/main/jniLibs/`, `android/barq.java` to `app/src/main/java/com/planetblindtech/barq/barq.java`, and `models/barq.tash` to `app/src/main/assets/barq.tash`.

```java
import com.planetblindtech.barq.barq;

try (barq engine = barq.fromAssets(context)) {
    String text = engine.diacritize("مرحبا بكم في مكتبة برق");
    String[] batch = engine.diacritizeBatch(new String[]{
        "فتح إعدادات الشبكة اللاسلكية",
        "تحديث تطبيقات النظام على الهاتف"
    });
}
```

### C / C++

C API (`cpp/include/tashkeel/barq.h`):

```c
#include <stdio.h>
#include <string.h>
#include "tashkeel/barq.h"

int main(void) {
    void* eng = barq_create("models/barq.tash");
    if (!eng) return 1;

    const char* text = "تعمل مكتبة برق على تشكيل النصوص العربية";
    char out_buf[4096];
    size_t out_len = 0;

    if (barq_diacritize_into(eng, text, strlen(text), out_buf, sizeof(out_buf), &out_len)) {
        printf("%.*s\n", (int)out_len, out_buf);
    }

    barq_destroy(eng);
    return 0;
}
```

C++17 API (`cpp/include/tashkeel/diacritizer.hpp`):

```cpp
#include <iostream>
#include "tashkeel/diacritizer.hpp"

int main() {
    tashkeel::Diacritizer engine;
    if (!engine.load("models/barq.tash")) return 1;
    std::cout << engine.diacritize("أعلنت الشركة عن إطلاق تحديثات النظام.") << "\n";
    return 0;
}
```

## Building from Source

```bash
# Linux (CMake)
./scripts/build_linux.sh

# Linux (GNU Make)
make -j"$(nproc)"

# Windows (MSVC)
scripts\build_windows.bat

# Windows (cross-compile with Zig)
./scripts/build_windows_zig.sh

# Android (NDK)
ANDROID_NDK_HOME=/path/to/android-ndk ./scripts/build_android.sh
```

## Testing

Run the C API test suite (`tests/test_c_api.c`) and Python/CLI test suite (`tests/test_barq.py`):

```bash
mkdir -p build
gcc -O2 -Wall -Wextra -Icpp/include tests/test_c_api.c linux/libbarq.so -Wl,-rpath,'$ORIGIN/../linux' -o build/test_c_api
./build/test_c_api models/barq.tash
pytest -v tests/test_barq.py
```

Verified local test results:

- **C API (`tests/test_c_api.c`):** Passed (`barq_*` and `tashkeel_*` symbols, `barq_diacritize_into` buffer bounds, weights, null guards, `vocab=355087`).
- **Model & Python/CLI suite (`tests/test_barq.py`):** All 5 tests passed (`models/barq.tash` CRC-32 `0x1f0f799b` integrity, Python wrapper, mixed-text preservation, CLI `--text`/`stdin`/`--file`/`--bench`, and bit-exact SHA-256 determinism across 1, 2, 4, and 8 threads).

## Benchmarks

### Speed

Reference throughput measured on Windows x86_64 AVX2 (varies by hardware and thread count):

| Target | Workload | 1 Thread | 4 Threads | 8 Threads |
|---|---|---|---|---|
| CLI (`barq.exe`) | MSA + Classical (534K words) | 56,741 words/s | 131,651 words/s | 167,816 words/s |
| CLI (`barq.exe`) | Mixed Arabic benchmark | 62,811 words/s | 123,926 words/s | 157,764 words/s |
| Python (`barq.dll`) | Mixed Arabic benchmark | 52,463 words/s | - | 158,050 words/s |

Model load time: 65–80 ms.

### Accuracy

| Dataset | Domain | Words | DER | WER | WER (No-End) | Irab Error |
|---|---|---|---|---|---|---|
| Unified 5-Set Total | MSA + Classical (11,142 sents) | 156,857 | 3.882% | 13.517% | 8.919% | 6.011% |
| Unified 6-Set Total | MSA + Classical + Fadel (11,440 sents) | 200,509 | 4.064% | 13.739% | 9.538% | 5.677% |
| Tigre Val-5k | Classical Hadith & Fiqh | 58,389 | 3.601% | 11.977% | 8.032% | 5.301% |
| Tigre Test-5k | Classical Hadith & Fiqh | 57,982 | 3.663% | 12.024% | 8.085% | 5.309% |
| Fadel (Parquet) | Classical Arabic (298 passages) | 43,652 | 4.780% | 14.538% | 11.761% | 4.476% |
| WikiNews 2014 | Modern News | 16,206 | 3.496% | 13.045% | 5.609% | 8.830% |
| WikiNews 2014 (Multi-ref) | Modern News | 15,358 | 3.425% | 12.723% | 5.469% | 8.653% |
| WikiNews 2024 (Multi-ref) | Modern News | 8,922 | 8.088% | 35.519% | 32.089% | 5.559% |
| I'rab Gold Test (ALL) | MSA + Tech (2,000 sents) | 18,912 | 2.798% | 11.210% | 8.873% | 3.395% |
| I'rab Gold Test (MSA) | Modern Standard Arabic (1,000 sents) | 9,325 | 2.831% | 11.635% | 8.933% | 3.828% |
| I'rab Gold Test (TECH) | Software & Tech UI (1,000 sents) | 9,587 | 2.765% | 10.796% | 8.814% | 2.973% |

You can also evaluate BARQ locally (and optionally compare against Rawi ONNX) using [`tests/benchmark_vs_rawi.py`](tests/benchmark_vs_rawi.py).

## Documentation

For pipeline internals, the `TZSH`/`TASH` binary format, and the `LightningBiIrab` architecture, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

GNU General Public License v3.0 or later. See [LICENSE](LICENSE).

## Acknowledgements

We thank [Riad Assoum](https://github.com/riadassoum) for his technical contributions, review, continued support throughout the development of BARQ, and for supporting BARQ as an experimental option in [Fasih](https://github.com/riadassoum/Fasih).
