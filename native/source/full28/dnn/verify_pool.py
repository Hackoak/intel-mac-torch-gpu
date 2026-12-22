"""Exercise both quantized pooling layouts, padding and ceil mode."""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

lib = ct.CDLL(
    str(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(torch.__file__).parent / "lib/libtinycudnn.dylib"
    )
)


def call(name, *args):
    status = getattr(lib, "cudnn" + name)(*args)
    assert status == 0, (name, status)


def ptr(t):
    return ct.c_void_p(t.data_ptr())


torch.manual_seed(543)
torch.set_num_threads(2)
with torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:

    def create(suffix):
        p = ct.c_void_p()
        call("Create" + suffix, ct.byref(p))
        stack.callback(call, "Destroy" + suffix, p)
        return p

    h = create("")
    call("SetStream", h, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
    p = create("PoolingDescriptor")
    call("SetPooling2dDescriptor", p, 3, 0, 3, 3, 1, 1, 2, 2)
    xdesc, ydesc = create("TensorDescriptor"), create("TensorDescriptor")
    for ceil in [False, True]:
        raw = torch.randint(-128, 128, (2, 5, 8, 10), dtype=torch.int8)
        expected = F.max_pool2d(raw.float(), 3, 2, 1, ceil_mode=ceil).to(torch.int8)
        for xf in [torch.contiguous_format, torch.channels_last]:
            for yf in [torch.contiguous_format, torch.channels_last]:
                x = raw.cuda().contiguous(memory_format=xf)
                y = torch.empty_like(expected, device="cuda", memory_format=yf)
                for desc, t in [(xdesc, x), (ydesc, y)]:
                    vector = ct.c_int * 4
                    call(
                        "SetTensorNdDescriptor",
                        desc,
                        3,
                        4,
                        vector(*t.shape),
                        vector(*t.stride()),
                    )
                    dims, strides = vector(), vector()
                    rank, dtype = ct.c_int(), ct.c_int()
                    call(
                        "GetTensorNdDescriptor",
                        desc,
                        4,
                        ct.byref(dtype),
                        ct.byref(rank),
                        dims,
                        strides,
                    )
                    assert (dtype.value, rank.value, tuple(dims), tuple(strides)) == (
                        3,
                        4,
                        tuple(t.shape),
                        t.stride(),
                    )
                call(
                    "PoolingForward",
                    h,
                    p,
                    ct.byref(ct.c_float(1)),
                    xdesc,
                    ptr(x),
                    ct.byref(ct.c_float(0)),
                    ydesc,
                    ptr(y),
                )
                torch.testing.assert_close(y.cpu(), expected)
print("Eight INT8 max pooling layout and ceil mode checks passed")
