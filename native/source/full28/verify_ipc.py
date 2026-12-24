"""P2.7 27-B: CUDA IPC.

Video memory shared between processes through the firmware server (RM_CMD_VRAM_EXPORT / IMPORT,
patches/fw-server/vram-ipc.patch) and the runtime's cudaIpc* calls (cudart_extra.c, tinynv-ipc.patch). Checked with
PyTorch's own sharing (torch.multiprocessing, spawn): a CUDA tensor read and written by a child process, an
interprocess event recorded in one process and waited on in the other, and the raw API's handle checks.
"""

import ctypes
import os

import torch
import torch.multiprocessing as mp

checks = 0


def check(cond, what):
    global checks
    checks += 1
    assert cond, what


def child(q, r):
    t, ev = q.get()
    torch.cuda.current_stream().wait_event(ev)       # an interprocess event from the parent
    r.put(float(t.sum()))
    t.mul_(2)
    torch.cuda.synchronize()
    done = torch.cuda.Event(interprocess=True)
    done.record()
    r.put(done.ipc_handle())


if __name__ == "__main__":
    mp.set_start_method("spawn")
    torch.cuda.init()
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    rt = ctypes.CDLL(os.path.join(lib, "libcudart.12.dylib"))

    x = torch.zeros(1 << 20, device="cuda")
    x.add_(torch.arange(1 << 20, device="cuda", dtype=torch.float32))
    ev = torch.cuda.Event(interprocess=True)
    ev.record()
    q, r = mp.Queue(), mp.Queue()
    p = mp.Process(target=child, args=(q, r))
    p.start()
    q.put((x, ev))
    want = float(torch.arange(1 << 20, dtype=torch.float64).sum())
    got = r.get(timeout=300)
    check(got == want, f"a child process reads a shared CUDA tensor ({got} vs {want})")
    handle = r.get(timeout=300)
    done = torch.cuda.Event.from_ipc_handle(torch.cuda.current_device(), handle)
    torch.cuda.current_stream().wait_event(done)
    p.join(120)
    check(p.exitcode == 0, f"child exited cleanly ({p.exitcode})")
    torch.cuda.synchronize()
    check(torch.equal(x, torch.arange(1 << 20, device="cuda", dtype=torch.float32) * 2),
          "the parent sees the child's writes after the child's interprocess event")

    # The raw API: a handle cannot be opened by the process that made it, as in CUDA; an event without
    # cudaEventInterprocess has no handle.
    h = (ctypes.c_char * 64)()
    y = torch.ones(1024, device="cuda")
    check(rt.cudaIpcGetMemHandle(h, ctypes.c_void_p(y.data_ptr())) == 0, "cudaIpcGetMemHandle")
    out = ctypes.c_void_p()
    check(rt.cudaIpcOpenMemHandle(ctypes.byref(out), h, 1) != 0, "the exporting process cannot open its own handle")
    rt.cudaGetLastError()
    e = ctypes.c_void_p()
    rt.cudaEventCreateWithFlags(ctypes.byref(e), 2)    # cudaEventDisableTiming only
    eh = (ctypes.c_char * 64)()
    check(rt.cudaIpcGetEventHandle(eh, e) != 0, "an ordinary event has no IPC handle")
    rt.cudaGetLastError()
    print(f"CUDA IPC: {checks} checks passed")
