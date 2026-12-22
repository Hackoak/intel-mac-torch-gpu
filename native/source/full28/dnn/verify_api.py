"""Exercise the installed Mach-O library directly, independently of ATen routing."""

import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path

import torch

# TINYDNN_LIB selects an uninstalled candidate library for pre-packaging checks.
lib = ct.CDLL(
    os.environ.get("TINYDNN_LIB")
    or str(Path(torch.__file__).parent / "lib/libtinycudnn.dylib")
)
BAD, UNSUPPORTED = 2000, 3000


def check(name, *args, expected=0):
    code = getattr(lib, "cudnn" + name)(*args)
    assert code == expected, (name, code, expected)


def ptr(tensor):
    return ct.c_void_p(tensor.data_ptr())


def main():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), ExitStack() as stack:

        def create(kind=""):
            p = ct.c_void_p()
            check("Create" + kind, ct.byref(p))
            stack.callback(check, "Destroy" + kind, p)
            return p

        handle = create()
        lib.cudnnGetLastErrorString.restype = None
        buf = ct.create_string_buffer(64)
        check("GetStream", handle, None, expected=BAD)
        lib.cudnnGetLastErrorString(buf, ct.c_size_t(len(buf)))
        assert b"2000" in buf.value
        lib.cudnnGetLastErrorString(buf, ct.c_size_t(len(buf)))
        assert not buf.value
        check("GetStream", handle, None, expected=BAD)
        lib.cudnnGetLastErrorString(buf, ct.c_size_t(4))
        assert buf.value == b"inv"
        check("SetStream", handle, ct.c_void_p(stream.cuda_stream))
        actual = ct.c_void_p()
        check("GetStream", handle, ct.byref(actual))
        assert actual.value == stream.cuda_stream

        x, y, bias = [create("TensorDescriptor") for _ in range(3)]
        w, c = create("FilterDescriptor"), create("ConvolutionDescriptor")
        desc = "SetTensor4dDescriptor"
        check(desc, x, 1, 0, 1, 1, 3, 3, expected=UNSUPPORTED)
        check(desc, x, 0, 0, 1, 1, 0, 3, expected=BAD)
        check(desc, x, 0, 0, 1, 1, 3, 3)
        check(desc, y, 0, 0, 1, 1, 2, 2)
        check(desc, bias, 0, 0, 1, 1, 1, 1)
        check("SetFilter4dDescriptor", w, 0, 0, 1, 1, 2, 2)
        check("SetConvolution2dDescriptor", c, 0, 0, 1, 1, 1, 1, 1, 0)
        check("SetConvolutionGroupCount", c, 0, expected=BAD)
        dims = [ct.c_int() for _ in range(4)]
        check("GetConvolution2dForwardOutputDim", c, x, w, *map(ct.byref, dims))
        assert [v.value for v in dims] == [1, 1, 2, 2]
        size = ct.c_size_t()
        query = "GetConvolutionForwardWorkspaceSize"
        check(query, handle, x, w, c, y, 1, ct.byref(size), expected=UNSUPPORTED)
        check(query, handle, x, w, c, y, 0, ct.byref(size))
        assert size.value > 0
        workspace = torch.empty(size.value, dtype=torch.uint8, device="cuda")
        src = torch.arange(9, dtype=torch.float32).cuda()
        weights = torch.ones(4, device="cuda")
        dst = torch.full((4,), 4.0, device="cuda")
        db = torch.full((1,), 2.0, device="cuda")
        alpha, beta = ct.byref(ct.c_float(2)), ct.byref(ct.c_float(-0.5))

        def run(n, expected):
            check(
                "ConvolutionForward",
                handle,
                alpha,
                x,
                ptr(src),
                w,
                ptr(weights),
                c,
                0,
                ptr(workspace),
                ct.c_size_t(n),
                beta,
                y,
                ptr(dst),
                expected=expected,
            )

        run(size.value - 1, BAD)
        assert dst.tolist() == [4.0] * 4
        run(size.value, 0)
        assert dst.tolist() == [14, 22, 38, 46]
        check(
            "ConvolutionBackwardBias", handle, alpha, y, ptr(dst), beta, bias, ptr(db)
        )
        assert db.item() == 239
        stream.synchronize()
    print("Native API passed (streams, descriptors, workspace, scaling, bias)")


if __name__ == "__main__":
    main()
