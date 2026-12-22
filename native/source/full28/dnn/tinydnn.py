"""Opt-in FX fusion for the Intel Mac TinyDNN wheel. No global patches."""

import ctypes as C
import operator
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from torch import fx, nn
from torch.nn import functional as F

_TYPES = {torch.float32: 0, torch.float16: 2, torch.bfloat16: 9}


@lru_cache(maxsize=1)
def _lib():
    if getattr(getattr(torch._C, "_cudnn", None), "implementation", None) != "TinyDNN":
        raise RuntimeError("This pass requires the TinyDNN wheel")
    return C.CDLL(str(Path(torch.__file__).parent / "lib/libtinycudnn.dylib"))


def _call(name, *args):
    status = getattr(_lib(), "cudnn" + name)(*args)
    if status:
        raise RuntimeError(f"{name} returned TinyDNN status {status}")


def _ptr(t):
    return C.c_void_p(t.data_ptr()) if t is not None else None


@contextmanager
def _descriptors(x, add):
    with torch.cuda.device(x.device), ExitStack() as resources:

        def new(kind):
            handle = C.c_void_p()
            _call("Create" + kind, C.byref(handle))
            resources.callback(_call, "Destroy" + kind, handle)
            return handle

        h = new("")
        _call("SetStream", h, C.c_void_p(torch.cuda.current_stream().cuda_stream))
        d, p = new("TensorDescriptor"), new("TensorDescriptor")
        _call("SetTensor4dDescriptor", d, 0, _TYPES[x.dtype], *x.shape)
        _call("SetTensor4dDescriptor", p, 0, 0, 1, x.shape[1], 1, 1)
        act = new("ActivationDescriptor")
        _call("SetActivationDescriptor", act, 1, 1, C.c_double(0))
        mode = 2 if add else 1
        size = C.c_size_t()
        _call(
            "GetBatchNormalizationTrainingExReserveSpaceSize",
            h,
            1,
            mode,
            act,
            d,
            C.byref(size),
        )
        yield (h, 1, mode), d, p, act, size


class _SpatialRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, z, momentum, eps):
        add = z is not None
        out = torch.empty_like(x)
        mu = torch.empty_like(weight)
        inv = torch.empty_like(weight)
        with _descriptors(x, add) as (head, d, p, act, n):
            reserve = torch.empty(n.value, dtype=torch.uint8, device=x.device)
            _call(
                "BatchNormalizationForwardTrainingEx",
                *head,
                C.byref(C.c_float(1)),
                C.byref(C.c_float(0)),
                d,
                _ptr(x),
                d if add else None,
                _ptr(z),
                d,
                _ptr(out),
                p,
                _ptr(weight),
                _ptr(bias),
                C.c_double(momentum),
                _ptr(mean),
                _ptr(var),
                C.c_double(eps),
                _ptr(mu),
                _ptr(inv),
                act,
                None,
                C.c_size_t(0),
                _ptr(reserve),
                n,
            )
        torch.autograd.graph.increment_version((mean, var))
        ctx.save_for_backward(x, weight, bias, out, mu, inv, reserve)
        ctx.add = add
        ctx.eps = eps
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w, b, y, mu, inv, mask = ctx.saved_tensors
        dy = grad.contiguous()
        dx, dw, db = torch.empty_like(x), torch.empty_like(w), torch.empty_like(b)
        dz = torch.empty_like(x) if ctx.add else None
        one, zero = C.byref(C.c_float(1)), C.byref(C.c_float(0))
        with _descriptors(x, ctx.add) as (head, d, p, act, n):
            _call(
                "BatchNormalizationBackwardEx",
                *head,
                one,
                zero,
                one,
                zero,
                d,
                _ptr(x),
                d,
                _ptr(y),
                d,
                _ptr(dy),
                d if ctx.add else None,
                _ptr(dz),
                d,
                _ptr(dx),
                p,
                _ptr(w),
                _ptr(b),
                _ptr(dw),
                _ptr(db),
                C.c_double(ctx.eps),
                _ptr(mu),
                _ptr(inv),
                act,
                None,
                C.c_size_t(0),
                _ptr(mask),
                n,
            )
        return dx, dw, db, None, None, dz, None, None


def _hooks(m):
    return m is not None and any(
        (
            m._forward_hooks,
            m._forward_pre_hooks,
            m._backward_hooks,
            m._backward_pre_hooks,
        )
    )


def _apply(bn, x, z, relu):
    params = (bn.weight, bn.bias, bn.running_mean, bn.running_var)
    if (
        bn.training
        and bn.track_running_stats
        and bn.affine
        and bn.momentum is not None
        and 0 <= bn.momentum <= 1
        and bn.eps >= 1e-5
        and x.is_cuda
        and x.ndim == 4
        and x.dtype in _TYPES
        and x.is_contiguous()
        and x.shape[1] == bn.num_features
        and x.shape[1] > 0
        and x.shape[1] < x.numel() < 2**31
        and torch.backends.cudnn.enabled
        and not torch.is_autocast_enabled("cuda")
        and not any(
            (
                nn.modules.module._global_forward_hooks,
                nn.modules.module._global_forward_pre_hooks,
                nn.modules.module._global_backward_hooks,
                nn.modules.module._global_backward_pre_hooks,
            )
        )
        and not _hooks(bn)
        and not _hooks(relu)
        and all(
            t is not None
            and t.device == x.device
            and t.dtype == torch.float32
            and t.shape == (bn.num_features,)
            and t.is_contiguous()
            for t in params
        )
        and (
            z is None
            or (
                isinstance(z, torch.Tensor)
                and z.shape == x.shape
                and z.dtype == x.dtype
                and z.device == x.device
                and z.is_contiguous()
            )
        )
    ):
        result = _SpatialRelu.apply(x, *params, z, bn.momentum, bn.eps)
        bn.num_batches_tracked.add_(1)
        return result
    y = bn(x)
    if z is not None:
        y = y + z
    return relu(y) if relu is not None else torch.relu(y)


def fuse(model: nn.Module) -> fx.GraphModule:
    """Return a graph sharing the original modules. Fuse adjacent, single-use
    BatchNorm2d, optional tensor addition and non-inplace ReLU in training.
    Use only with FX-traceable modules and first-order differentiation.
    """
    _lib()
    module = fx.symbolic_trace(model)
    graph = module.graph
    for node in list(graph.nodes):
        relu = None
        if node.op == "call_module":
            relu = module.get_submodule(node.target)
            if type(relu) is not nn.ReLU or relu.inplace:
                continue
        elif node.op != "call_function" or node.target not in (F.relu, torch.relu):
            continue
        if len(node.args) != 1 or node.kwargs.get("inplace", False):
            continue
        prev = node.args[0]
        if (
            not isinstance(prev, fx.Node)
            or node.prev is not prev
            or len(prev.users) != 1
        ):
            continue
        z = None
        bn = prev
        if (
            prev.op == "call_function"
            and prev.target in (operator.add, torch.add)
            and not prev.kwargs
            and len(prev.args) == 2
        ):
            bn, z = prev.args
            if z is prev.prev:
                bn, z = z, bn
            if not isinstance(z, fx.Node) or bn is not prev.prev:
                continue
        if (
            bn.op != "call_module"
            or type(module.get_submodule(bn.target)) is not nn.BatchNorm2d
        ):
            continue
        if len(bn.users) != 1 or len(bn.args) != 1 or bn.kwargs or z is bn:
            continue
        with graph.inserting_before(node):
            norm = graph.get_attr(bn.target)
            activation = graph.get_attr(node.target) if relu is not None else None
            replacement = graph.call_function(_apply, (norm, bn.args[0], z, activation))
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        if prev is not bn:
            graph.erase_node(prev)
        graph.erase_node(bn)
    graph.lint()
    module.recompile()
    return module
