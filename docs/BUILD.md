# Building llama.cpp with Vulkan on Windows (Polaris)

Polaris is not supported by ROCm and has no CUDA. The Vulkan backend is the only real option, and on Windows it has to be built from source — the official release binaries are not compiled for GCN 4.

This is the exact sequence that worked, including the three failure modes that cost the most time.

## Prerequisites

| Tool | Version used | Notes |
|---|---|---|
| Visual Studio Build Tools | MSVC 14.44 | `vcvars64.bat` must be callable |
| CMake | 4.5 | any 3.25+ should work |
| Ninja | 1.11+ | much faster than MSBuild here |
| Vulkan SDK | 1.x | needs `glslc`, `vulkan-1.lib`, SPIRV-Headers |
| GPU driver | any Vulkan 1.2+ driver | RX 590 reports Vulkan 1.2 |

There is no package manager requirement. Everything below avoids 7-Zip, winget, and conda, because on a locked-down workstation none of them were available.

## Pin the commit first

The flags this repository depends on (`--moe-cache-mib`, `--spec-type draft-mtp`, `-cmoe`) are not stable across releases. Everything here was verified on:

```
git checkout bf062c60187c94a50aa292ed79fda3e1f0e03ab1
```

Quantization (`scripts/quantize_mix.ps1`) used the CPU build from `b12858`. A newer commit may compile cleanly and still reject these flags, so check `llama-server --help` before debugging anything else.

## Step 1 — get a working Vulkan SDK

If you can install the LunarG SDK normally, do that and skip ahead. On this machine three different silent-install flags all exited with code 1, so the SDK had to be extracted by hand.

The vendor installer is a Qt Installer Framework bundle: a small executable with 7z archives appended after it. Extract them by scanning for the 7z signature and computing each archive's boundary:

```python
# parse7z.py — locate embedded 7z archives inside an installer
import struct, sys

SIG = b'\x37\x7a\xbc\xaf\x27\x1c'
data = open(sys.argv[1], 'rb').read()

pos, found = 0, []
while True:
    i = data.find(SIG, pos)
    if i < 0:
        break
    # 7z signature(6) + version(2) + crc(4) + next_off(8) + next_size(8) + next_crc(4)
    next_off, next_size = struct.unpack('<QQ', data[i+12:i+28])
    end = i + 32 + next_off + next_size
    found.append((i, end))
    pos = end

for n, (s, e) in enumerate(found):
    open(f'pkg_{n}.7z', 'wb').write(data[s:e])
    print(n, s, e - s)
```

Then extract each `pkg_*.7z` with any standalone `7za.exe` (a copy ships inside most installers). You want the package containing `glslc.exe`, `vulkan-1.lib`, and the `spirv-headers` CMake config.

Set `VULKAN_SDK` to wherever you extracted it.

**Do not** copy `mt.exe` / `rc.exe` out of the Windows SDK into the Vulkan tree — the copies fail with `0xC0000135` (missing DLL). Point CMake at the 8.3 short path of the real Windows SDK instead (step 3).

## Step 2 — configure

```powershell
cmake -G Ninja -B build-vk -S llama.cpp `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe `
  -DBUILD_SHARED_LIBS=ON `
  -DGGML_BACKEND_DL=ON `
  -DGGML_NATIVE=OFF `
  -DGGML_CPU_ALL_VARIANTS=ON `
  -DGGML_VULKAN=ON `
  -DLLAMA_CURL=OFF `
  -DLLAMA_BUILD_TESTS=OFF `
  -DVULKAN_SDK=C:/VulkanSDK `
  -DCMAKE_PREFIX_PATH=C:/VulkanSDK
```

`GGML_CPU_ALL_VARIANTS` refuses to configure without `GGML_BACKEND_DL=ON`. This is a hard requirement, not a suggestion.

## Step 3 — the shader generator (three separate problems)

The Vulkan backend generates its SPIR-V shaders through an `ExternalProject` that re-invokes CMake in a separate build tree. That sub-build does not inherit your environment, which produces three distinct failures in sequence.

**Problem 1 — no compiler.** The sub-build cannot find `cl.exe`:

```
CMake Error: CMAKE_C_COMPILER not set
```

Fix: pass the compilers explicitly into the ExternalProject's `CMAKE_ARGS`, inside `ggml/src/ggml-vulkan/CMakeLists.txt`.

**Problem 2 — no `mt.exe`.** Linking the shader generator fails:

```
-E vs_link_exe --mt=CMAKE_MT-NOTFOUND
```

Fix: pass `CMAKE_MT` and `CMAKE_RC_COMPILER` using short 8.3 paths, because the real paths contain spaces:

```
C:/PROGRA~2/WI3CF2~1/10/bin/100261~1.0/x64/mt.exe
C:/PROGRA~2/WI3CF2~1/10/bin/100261~1.0/x64/rc.exe
```

Find your own short paths with `cmd /c dir /x "C:\Program Files (x86)\Windows Kits\10\bin"`.

**Problem 3 — stale stamps.** After editing the ExternalProject definition, CMake may not re-run it. Delete these before rebuilding:

```
build-vk/ggml/src/ggml-vulkan/vulkan-shaders-gen-prefix
build-vk/ggml/src/ggml-vulkan/vulkan-shaders-gen-stamp
```

## Step 4 — build

```powershell
cmd /c "call vcvars64.bat && cmake --build build-vk --target llama-server"
```

A cold build is ~570 steps and 10–15 minutes, most of it shader compilation. Do not interrupt it.

## Incremental rebuilds

After changing host-side code (for example `src/llama-moe-cache.cpp`), only ~11 steps rerun — about 1–2 minutes. Two rules:

1. **Kill the server first.** A running `llama-server` holds `bin\llama.dll` open and the link fails with `LNK1104: cannot open file bin\llama.dll`.
2. **Do not touch shader sources** unless you want the full 570-step rebuild.

```powershell
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
cmd /c "call vcvars64.bat && cmake --build build-vk --target llama-server"
```

## Verifying the backend

```powershell
.\bin\llama-server.exe --list-devices
```

You should see the Polaris device with its Vulkan device name and total VRAM. If it reports the CPU only, `GGML_VULKAN` did not take effect or `ggml-vulkan.dll` is missing next to the executable — with `GGML_BACKEND_DL=ON` the backend is a separate DLL that must sit beside `llama-server.exe`.

## Notes specific to Polaris

- Polaris reports Vulkan 1.2 but lacks several extensions newer backends assume. If shader compilation succeeds but dispatch crashes, the issue is usually a workgroup or subgroup assumption, not your model.
- There is no INT8 dot-product instruction. Quantized matmul runs on the FP16/FP32 path, which is why this card is bandwidth-bound rather than compute-bound.
- The graphics queue is used for compute by default in some builds. Setting `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` was stable here; the alternative dedicated-compute-queue path was not.
