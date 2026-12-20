# BARQ

BARQ is a fast Arabic diacritization (Tashkeel) library developed by [PlanetBlindTech](https://github.com/PlanetBlindTech) with assistance from [Riad Assoum](https://github.com/riadassoum) for screen readers and Arabic TTS pipelines.

It combines a statistical and morphological decoder with a quantized neural model (`LightningBiIrab`) in a single 5.12 MB model file (`models/barq.tash`).

## Highlights

- **High speed:** Sustains 63K–79K words/s on a single thread and over 200K–300K words/s multi-threaded, with ~28–32 ms model load time.
- **Compact model:** Ships as a single model (`models/barq.tash`) covering 372,732 indexed words plus OOV and morphological analysis.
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

- **C API (`tests/test_c_api.c`):** Passed (`barq_*` and `tashkeel_*` symbols, `barq_diacritize_into` buffer bounds, `barq_diacritize_ex` / `style_flags`, weights, null guards, `vocab=372732`).
- **Model & Python/CLI suite (`tests/test_barq.py`):** All 10 tests passed (`models/barq.tash` CRC-32 `0xc11b2ccf` integrity, Python wrapper, mixed-text preservation, per-call thread-safe options, style flags & diptotes, UTF-16/emoji parity, morphological regressions, CLI `--text`/`stdin`/`--file`/`--bench`, and bit-exact SHA-256 determinism across 1, 2, 4, and 8 threads).

## Benchmarks

### Speed

Reference throughput measured on Windows x86_64 AVX2 (varies by hardware and thread count):

| Target | Workload | 1 Thread | 4 Threads | 8 Threads |
|---|---|---|---|---|
| CLI (`barq.exe`) | MSA + Classical (534K words) | 63,530 words/s | 154,543 words/s | 201,292 words/s |
| CLI (`barq.exe`) | Mixed Arabic benchmark | 72,567 words/s | 188,816 words/s | 229,067 words/s |
| Python (`barq.dll`) | Mixed Arabic benchmark | 78,626 words/s | 294,930 words/s | 304,253 words/s |

Model load time: 28–32 ms.

### Accuracy

| Dataset | Domain | Words | DER | WER | WER (No-End) | Irab Error |
|---|---|---|---|---|---|---|
| Unified 5-Set Total | MSA + Classical (11,142 sents) | 157,866 | 3.740% | 13.053% | 8.793% | 5.575% |
| Unified 6-Set Total | MSA + Classical + Fadel (11,440 sents) | 201,518 | 3.930% | 13.308% | 9.420% | 5.274% |
| Tigre Val-5k | Classical Hadith & Fiqh | 58,389 | 3.533% | 11.766% | 8.013% | 5.051% |
| Tigre Test-5k | Classical Hadith & Fiqh | 57,983 | 3.587% | 11.774% | 8.021% | 5.060% |
| Fadel (Parquet) | Classical Arabic (298 passages) | 43,652 | 4.683% | 14.231% | 11.688% | 4.185% |
| WikiNews 2014 | Modern News | 16,206 | 3.175% | 11.749% | 5.257% | 7.695% |
| WikiNews 2014 (Multi-ref) | Modern News | 16,206 | 3.084% | 11.465% | 5.041% | 7.608% |
| WikiNews 2024 (Multi-ref) | Modern News | 9,082 | 7.815% | 34.662% | 31.733% | 4.823% |
| I'rab Gold Test (ALL) | MSA + Tech (2,000 sents) | 18,912 | 2.695% | 10.866% | 8.730% | 3.093% |
| I'rab Gold Test (MSA) | Modern Standard Arabic (1,000 sents) | 9,325 | 2.671% | 11.110% | 8.686% | 3.399% |
| I'rab Gold Test (TECH) | Software & Tech UI (1,000 sents) | 9,587 | 2.719% | 10.629% | 8.772% | 2.795% |

## Documentation

For pipeline internals, the `TZSH`/`TASH` binary format, and the `LightningBiIrab` architecture, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

GNU General Public License v3.0 or later. See [LICENSE](LICENSE).

## Acknowledgements

We thank [Riad Assoum](https://github.com/riadassoum) for his technical contributions, review, continued support throughout the development of BARQ, and for supporting BARQ as an experimental option in [Fasih](https://github.com/riadassoum/Fasih).
