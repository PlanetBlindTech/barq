CXX = g++
UNAME_M := $(shell uname -m)
ARCH_FLAGS := -pthread
AVX2_OBJ :=
ifeq ($(UNAME_M),x86_64)
ARCH_FLAGS += -DBARQ_RUNTIME_AVX2=1 -flto
AVX2_OBJ := build/linux/neural_irab_avx2.o
endif
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -fno-rtti -ffunction-sections -fdata-sections -fPIC -fvisibility=hidden -fvisibility-inlines-hidden $(ARCH_FLAGS) -Icpp/include
LDFLAGS = -Wl,--gc-sections -Wl,--exclude-libs,ALL
HEADERS := $(wildcard cpp/include/tashkeel/*.hpp cpp/include/tashkeel/*.h cpp/include/tashkeel/*.inc)

all: build/linux/libbarq.so build/linux/barq

build/linux:
	mkdir -p build/linux

build/linux/diacritizer.o: cpp/src/diacritizer.cpp $(HEADERS) | build/linux
	$(CXX) $(CXXFLAGS) -c -o $@ $<

build/linux/neural_irab_avx2.o: cpp/src/neural_irab_avx2.cpp $(HEADERS) | build/linux
	$(CXX) $(CXXFLAGS) -march=x86-64-v3 -c -o $@ $<

build/linux/libbarq.so: build/linux/diacritizer.o $(AVX2_OBJ) cpp/src/c_api.cpp $(HEADERS) | build/linux
	$(CXX) $(CXXFLAGS) -shared $(LDFLAGS) -Wl,--version-script=cpp/barq_exports.map -o $@ build/linux/diacritizer.o $(AVX2_OBJ) cpp/src/c_api.cpp

build/linux/barq: build/linux/diacritizer.o $(AVX2_OBJ) cpp/src/cli.cpp $(HEADERS) | build/linux
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ build/linux/diacritizer.o $(AVX2_OBJ) cpp/src/cli.cpp

clean:
	rm -rf build build_linux build_android build_win

.PHONY: all clean
