# runbare-shims — Open-Source Bare-Metal Model Shims for runbare
.PHONY: nemotron3-cuda-sm121 nemotron3-native clean

CUDA_IMG ?= nvidia/cuda:13.0.0-devel-ubuntu24.04

# Cross-compile for NVIDIA DGX Spark / GB10 (linux/arm64, sm_121) via Docker
nemotron3-cuda-sm121:
	@mkdir -p build
	docker run --rm --platform linux/arm64 -v "$(CURDIR)":/work -w /work $(CUDA_IMG) \
		bash -c "nvcc -O3 -std=c++17 -gencode arch=compute_121,code=sm_121 -Xcompiler -fPIC --shared -Inemotron3/cuda nemotron3/cuda/nemotron3_cuda_abi.cu -lcublas -lcublasLt -o build/librunbare_nemotron3_cuda.so && strip --strip-unneeded build/librunbare_nemotron3_cuda.so && ls -lh build/librunbare_nemotron3_cuda.so"

# Native Linux CUDA build (override ARCH=sm_89 / sm_120a / sm_121)
ARCH ?= sm_121
nemotron3-native:
	@mkdir -p build
	nvcc -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC --shared -Inemotron3/cuda nemotron3/cuda/nemotron3_cuda_abi.cu -lcublas -lcublasLt -o build/librunbare_nemotron3_cuda.so
	strip --strip-unneeded build/librunbare_nemotron3_cuda.so

clean:
	rm -rf build
