# runbare-shims

Open-source bare-metal CUDA/Metal model shims for [**runbare**](https://runbare.dev) (`bare` & `bared`).

## Included Shims

| Shim | Target Hardware | Architecture |
| :--- | :--- | :--- |
| **`nemotron3/cuda`** (`librunbare_nemotron3_cuda.so`) | NVIDIA Blackwell (`sm_121` / DGX Spark GB10) | Nemotron-3 hybrid Mamba-2 + MoE CUDA kernel library |

## Building

### Native Linux (CUDA Toolkit 13.0+)
```bash
make nemotron3-native ARCH=sm_121
```

### Cross-Compile via Docker (from macOS / x86_64)
```bash
make nemotron3-cuda-sm121
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
