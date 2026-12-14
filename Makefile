PICO_SDK_PATH ?= $(HOME)/.pico-sdk/sdk/2.1.0
PICO_TOOLCHAIN_PATH ?= $(HOME)/.pico-sdk/toolchain/13_3_Rel1/bin
LF_JAVA_HOME ?= /opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
LFC ?= $(HOME)/.local/bin/lfc

ENV := JAVA_HOME=$(LF_JAVA_HOME) PICO_BOARD=pololu_3pi_2040_robot PICO_SDK_PATH=$(PICO_SDK_PATH) PICO_TOOLCHAIN_PATH=$(PICO_TOOLCHAIN_PATH) PATH="$(LF_JAVA_HOME)/bin:$(PICO_TOOLCHAIN_PATH):$(PATH)"

.PHONY: all tflm drive clean

all: drive

tflm:
	@if [ ! -f build/tflm/CMakeCache.txt ]; then \
	  cmake -S third_party/pico-tflmicro -B build/tflm \
	    -DPICO_BOARD=pololu_3pi_2040_robot \
	    -DPICO_SDK_PATH=$(PICO_SDK_PATH) \
	    -DPICO_TOOLCHAIN_PATH=$(PICO_TOOLCHAIN_PATH) \
	    -DCMAKE_BUILD_TYPE=Release; \
	fi
	cmake --build build/tflm --target pico-tflmicro -j 8

drive: tflm
	$(ENV) $(LFC) src/EmgDrive.lf

clean:
	rm -rf src-gen bin include build
