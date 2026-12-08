"""Compile `turn_net_kernels.cu` -> portable `turn_net_kernels.ptx` (compute_75) via NVRTC."""
from __future__ import annotations

import ctypes
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CU_PATH = os.path.join(HERE, "turn_net_kernels.cu")
PTX_PATH = os.path.join(HERE, "turn_net_kernels.ptx")


def find_nvrtc() -> str:
    if os.name == "nt":
        cands = sorted(
            glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\nvrtc64_*.dll"),
            reverse=True,
        )
        cands = [p for p in cands if "builtins" not in os.path.basename(p).lower()]
        if cands:
            return cands[0]
        raise FileNotFoundError("Could not locate nvrtc64_*.dll under NVIDIA GPU Computing Toolkit")
    return "libnvrtc.so"


def main() -> int:
    nvrtc_path = find_nvrtc()
    print(f"Using NVRTC: {nvrtc_path}")
    nvrtc = ctypes.CDLL(nvrtc_path)
    src = open(CU_PATH, "rb").read()
    prog = ctypes.c_void_p(0)
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"turn_net_kernels.cu", 0, None, None)
    assert rc == 0, f"nvrtcCreateProgram failed: {rc}"

    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_75", b"--std=c++14")
    rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
    log_sz = ctypes.c_size_t(0)
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        log = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        print("NVRTC log:\n" + log.value.decode("utf-8", errors="replace"))
    if rc != 0:
        raise RuntimeError(f"nvrtcCompileProgram failed with rc={rc}")

    ptx_sz = ctypes.c_size_t(0)
    assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz)) == 0
    ptx = ctypes.create_string_buffer(ptx_sz.value)
    assert nvrtc.nvrtcGetPTX(prog, ptx) == 0
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    # Keep NUL terminator stripped on disk; Rust passes NUL-terminated buffer to cuModuleLoadData.
    raw = ptx.raw.split(b"\x00", 1)[0]
    with open(PTX_PATH, "wb") as f:
        f.write(raw)
    print(f"Wrote {PTX_PATH} ({len(raw):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
