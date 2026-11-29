"""Version-pinned optional MACA wave provider; ship source, not a binary."""

import ctypes as C
from hashlib import sha256
import os
from pathlib import Path
import re


def provider(torch):
    path=Path(os.environ["C500_GEMMA_WAVE_LIB"])
    want=os.environ["C500_GEMMA_WAVE_SHA256"]
    if (not path.is_absolute() or not path.is_file() or not re.fullmatch(r"[0-9a-f]{64}",want)
            or sha256(path.read_bytes()).hexdigest()!=want):
        raise RuntimeError("Gemma wave provider library must match the qualified digest")
    lib=C.CDLL(str(path.resolve()))
    call=lib.c500_gemma_wave
    call.argtypes=[C.c_void_p]*6+[C.c_int]*3+[C.c_float,C.c_void_p]
    call.restype=C.c_int

    def run(x,residual,weight,eps):
        y=torch.empty_like(x)
        r=torch.empty_like(x) if residual is not None else None
        stream=torch.cuda.current_stream(x.device)
        rc=call(x.data_ptr(),residual.data_ptr() if residual is not None else None,weight.data_ptr(),
                y.data_ptr(),r.data_ptr() if r is not None else None,None,x.shape[0],4,1,eps,stream.cuda_stream)
        if rc:
            raise RuntimeError(f"ordered Gemma wave launch failed: {rc}")
        return y,r

    return run
