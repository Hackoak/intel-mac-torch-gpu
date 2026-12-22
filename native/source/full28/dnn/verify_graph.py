"""Exercise a fixed-shape convolution execution plan through the cuDNN 9 C ABI."""

import ctypes as ct
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_extended import BAD, UNSUPPORTED, check, close, ptr, ref  # noqa: E402

# cudnn_graph.h descriptor and attribute enums pinned by headers.py.
CONV, ENGINE, CONFIG, PLAN, OP, GRAPH, PACK, TENSOR = 1, 2, 3, 5, 10, 15, 16, 17
HANDLE, DTYPE, INT64, FLOAT, POINTER, MODE, DESC = 0, 1, 3, 4, 6, 7, 15
i64 = ct.c_int64
pointer = ct.c_void_p


def run(dynamic=False):
    torch.manual_seed(289)
    torch.set_num_threads(2)
    with torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:
        h = pointer()
        check("Create", ref(h))
        stack.callback(check, "Destroy", h)
        check("SetStream", h, pointer(torch.cuda.current_stream().cuda_stream))

        def node(kind):
            d = pointer()
            check("BackendCreateDescriptor", kind, ref(d))
            stack.callback(check, "BackendDestroyDescriptor", d)
            return d

        def attr(d, key, typ, *values, expected=0):
            t = {
                INT64: i64,
                FLOAT: ct.c_float,
                DTYPE: ct.c_int,
                MODE: ct.c_int,
                2: ct.c_bool,
                8: ct.c_int,
                14: ct.c_int,
                18: ct.c_int,
            }.get(typ, pointer)
            args = (t * len(values))(*values)
            check(
                "BackendSetAttribute",
                d,
                key,
                typ,
                i64(len(values)),
                args,
                expected=expected,
            )

        def finish(d):
            check("BackendFinalize", d)
            return d

        def get(d, key):
            value, count = i64(), i64()
            check("BackendGetAttribute", d, key, INT64, i64(1), ref(count), ref(value))
            assert count.value == 1
            return value.value

        def tensor(t, uid, virtual=False):
            d = node(TENSOR)
            attr(d, 900, INT64, 4)
            attr(d, 901, DTYPE, 0)
            attr(d, 902, INT64, *t.shape)
            attr(d, 903, INT64, *t.stride())
            attr(d, 906, INT64, uid)
            attr(d, 907, 2, virtual)
            return finish(d)

        check("BackendCreateDescriptor", 6, ref(pointer()), expected=UNSUPPORTED)
        a = torch.randn(2, 4, 8, 9)
        b = torch.randn(6, 2, 3, 3)
        result = F.conv2d(a, b, padding=1, groups=2)
        conv = node(CONV)
        check("BackendFinalize", conv, expected=BAD)
        attr(conv, 100, DTYPE, 0)
        attr(conv, 101, MODE, 1)
        for key in (102, 103, 104, 105):
            attr(conv, key, INT64, 1, 1)
        attr(conv, 106, INT64, 2)
        op = node(OP)
        attr(op, 700, FLOAT, 1.5)
        attr(op, 701, FLOAT, -0.25)
        attr(op, 702, DESC, finish(conv))
        attr(op, 703, DESC, tensor(b, 12))
        attr(op, 704, DESC, tensor(a, 11))
        attr(op, 705, DESC, tensor(result, 13))
        graph = node(GRAPH)
        attr(graph, 800, HANDLE, h)
        attr(graph, 801, DESC, finish(op))
        finish(graph)
        assert get(graph, 802) == 1
        engine = node(ENGINE)
        attr(engine, 1300, DESC, graph)
        attr(engine, 1301, INT64, 0)
        cfg = node(CONFIG)
        attr(cfg, 300, DESC, finish(engine))
        plan = node(PLAN)
        attr(plan, 400, HANDLE, h)
        attr(plan, 401, DESC, finish(cfg))
        finish(plan)
        n = get(plan, 402)
        assert n == get(cfg, 303) and n > 0
        work = torch.empty(n, dtype=torch.uint8, device="cuda")
        x, w = a.cuda(), b.cuda()
        for uid in (99, 11, 11):
            y = torch.ones_like(result, device="cuda")
            pack = node(PACK)
            attr(pack, 1000, INT64, 13, uid, 12)
            attr(pack, 1001, POINTER, ptr(y), ptr(x), ptr(w))
            attr(pack, 1003, POINTER, ptr(work))
            finish(pack)
            check("BackendExecute", h, plan, pack, expected=BAD if uid == 99 else 0)
            close(y, torch.ones_like(result) if uid == 99 else result * 1.5 - 0.25)

        def point(mode, x, y, b=None):
            props = node(0)
            attr(props, 0, 14, mode)
            attr(props, 1, DTYPE, 0)
            d = node(13)
            attr(d, 750, DESC, finish(props))
            attr(d, 751, DESC, x)
            if b:
                attr(d, 752, DESC, b)
            attr(d, 753, DESC, y)
            return finish(d)

        def select(ops, mode, cache=None, incompatible=False):
            graph = node(GRAPH)
            attr(graph, 800, HANDLE, h)
            attr(graph, 801, DESC, *ops)
            if cache is not None:
                attr(graph, 803, 2, True)
            finish(graph)
            if cache is not None and not cache:
                descriptor = node(34)
                attr(descriptor, 2400, DESC, graph)
                cache.append(finish(descriptor))
            heur = node(4)
            attr(heur, 200, 8, mode)
            attr(heur, 201, DESC, graph)
            finish(heur)
            count = i64()
            check("BackendGetAttribute", heur, 202, DESC, i64(0), ref(count), None)
            assert count.value == 1
            cfg = node(CONFIG)
            check("BackendGetAttribute", heur, 202, DESC, i64(1), ref(count), ref(cfg))
            plan = node(PLAN)
            if cache:
                attr(plan, 406, DESC, cache[0])
            attr(plan, 401, DESC, cfg)
            if incompatible:
                check("BackendFinalize", plan, expected=BAD)
                return None
            return finish(plan)

        bias = torch.randn(1, 6, 1, 1)
        factor = torch.randn(1, 6, 1, 1)
        gb, gf = bias.cuda(), factor.cuda()
        first, second, third = [tensor(result, i, True) for i in (20, 21, 22)]
        op2 = node(OP)
        attr(op2, 702, DESC, conv)
        attr(op2, 703, DESC, tensor(b, 12))
        attr(op2, 704, DESC, tensor(a, 11))
        attr(op2, 705, DESC, first)
        ops = [
            point(100, third, tensor(result, 13)),
            point(1, second, third, tensor(factor, 15)),
            point(0, first, second, tensor(bias, 14)),
            finish(op2),
        ]
        for mode in (0, 1, 2, 3):
            plan = select(ops, mode)
            ws = torch.empty(get(plan, 402), device="cuda", dtype=torch.uint8)
            y = torch.zeros_like(result, device="cuda")
            pack = node(PACK)
            attr(pack, 1000, INT64, 14, 13, 15, 12, 11)
            attr(pack, 1001, POINTER, ptr(gb), ptr(y), ptr(gf), ptr(w), ptr(x))
            attr(pack, 1003, POINTER, ptr(ws))
            check("BackendExecute", h, plan, finish(pack))
            close(y, F.relu((result + bias) * factor))
        for ops in [[point(21, first, second), point(21, second, first)], [op2, op2]]:
            bad = node(GRAPH)
            attr(bad, 801, DESC, *ops)
            check("BackendFinalize", bad, expected=BAD)
        print(
            "Graph scheduling, broadcast, heuristics and invalid dependency checks passed"
        )
        if dynamic:

            def reduce_last(mode, src, dst):
                props = node(21)
                attr(props, 1600, 18, mode)
                attr(props, 1601, DTYPE, 0)
                op = node(22)
                attr(op, 1612, DESC, finish(props))
                attr(op, 1610, DESC, src)
                attr(op, 1611, DESC, dst)
                return finish(op)

            def execute_math(steps, inputs):
                plan = select(steps, 0)
                ws = torch.empty(
                    max(1, get(plan, 402)), device="cuda", dtype=torch.uint8
                )
                pack = node(PACK)
                attr(pack, 1000, INT64, *inputs.keys())
                attr(pack, 1001, POINTER, *[ptr(t) for t in inputs.values()])
                attr(pack, 1003, POINTER, ptr(ws))
                check("BackendExecute", h, plan, finish(pack))

            # Exceed both the historical 32-op and 96 external-ID limits.
            seed = torch.randn(2, 3, 4, 5)
            current = tensor(seed, 1000)
            chain = []
            bindings = {1000: seed.cuda()}
            for j in range(1, 101):
                dest = tensor(seed, 1000 + j)
                chain.append(point(100, current, dest))
                bindings[1000 + j] = torch.empty_like(seed, device="cuda")
                current = dest
            execute_math(chain[::-1], bindings)
            for j in range(1, 101):
                close(bindings[1000 + j], seed.relu())
            print("100-operation reverse graph with 101 external tensors passed")
            # Reverse producer order and broadcast both batch axes.
            lhs = torch.randn(2, 1, 5, 7) * 10
            rhs = torch.randn(1, 3, 7, 11)
            scores = lhs @ rhs
            rows = scores[..., :1].contiguous()
            mm = node(18)
            attr(mm, 1500, DTYPE, 0)
            prod = node(19)
            attr(prod, 1523, DESC, finish(mm))
            attr(prod, 1520, DESC, tensor(lhs, 31))
            attr(prod, 1521, DESC, tensor(rhs, 32))
            logits, shifted, exp = [tensor(scores, i, True) for i in range(33, 36)]
            maximum, den = [tensor(rows, i, True) for i in (36, 37)]
            attr(prod, 1522, DESC, logits)
            probs = torch.empty_like(scores, device="cuda")
            execute_math(
                [
                    point(6, exp, tensor(scores, 38), den),
                    reduce_last(0, exp, den),
                    point(13, shifted, exp),
                    point(9, logits, shifted, maximum),
                    reduce_last(3, logits, maximum),
                    finish(prod),
                ],
                {31: lhs.cuda(), 32: rhs.cuda(), 38: probs},
            )
            close(probs, scores.softmax(-1))
            for mode, fn in [
                (4, torch.sqrt),
                (101, torch.tanh),
                (102, torch.sigmoid),
                (104, F.gelu),
            ]:
                result_gpu = torch.empty_like(probs)
                execute_math(
                    [point(mode, tensor(scores, 31), tensor(scores, 32))],
                    {31: probs, 32: result_gpu},
                )
                close(result_gpu, fn(probs.cpu()))
            avg = torch.empty_like(rows, device="cuda")
            execute_math(
                [reduce_last(5, tensor(scores, 31), tensor(rows, 32))],
                {31: probs, 32: avg},
            )
            close(avg, probs.cpu().mean(-1, keepdim=True))
            # Reductions over any axes: each output extent equals the input's or 1.
            vol = torch.randn(3, 4, 5, 6)
            ops = {0: lambda t, d: t.sum(d, keepdim=True),
                   3: lambda t, d: t.amax(d, keepdim=True),
                   5: lambda t, d: t.mean(d, keepdim=True)}
            for dims_ in ((0,), (1,), (2,), (0, 2), (1, 3), (0, 1, 2, 3)):
                shape = [1 if i in dims_ else vol.shape[i] for i in range(4)]
                for mode, fn in ops.items():
                    out = torch.empty(shape, device="cuda")
                    execute_math(
                        [reduce_last(mode, tensor(vol, 41), tensor(out.cpu(), 42))],
                        {41: vol.cuda(), 42: out},
                    )
                    close(out, fn(vol, dims_))
            # Rank-3 operands with a broadcast batch dimension.
            for left, right in (((4, 5, 7), (1, 7, 3)), ((1, 5, 7), (4, 7, 3)),
                                ((4, 5, 7), (4, 7, 3))):
                lhs3, rhs3 = torch.randn(*left), torch.randn(*right)
                want = lhs3 @ rhs3
                mm3 = node(18)
                attr(mm3, 1500, DTYPE, 0)
                prod3 = node(19)
                attr(prod3, 1523, DESC, finish(mm3))
                attr(prod3, 1520, DESC, tensor(lhs3, 51))
                attr(prod3, 1521, DESC, tensor(rhs3, 52))
                attr(prod3, 1522, DESC, tensor(want, 53))
                got = torch.empty_like(want, device="cuda")
                execute_math([finish(prod3)], {51: lhs3.cuda(), 52: rhs3.cuda(), 53: got})
                close(got, want)
            print("Any-axis reductions and rank-3 batched matmul graphs passed")
            print(
                "Batched matmul, stable softmax, reductions and activation graphs passed"
            )
            # One plan produces both convolution derivatives from a shared dy.
            grad = torch.randn_like(result)
            ax = a.requires_grad_()
            bw = b.requires_grad_()
            dx, dw = torch.autograd.grad(
                F.conv2d(ax, bw, padding=1, groups=2), (ax, bw), grad
            )
            ops = []
            for kind, base, weight, input_ in [
                (12, 706, tensor(b, 12), tensor(dx, 14)),
                (11, 712, tensor(dw, 15), tensor(a, 11)),
            ]:
                operation = node(kind)
                attr(operation, base, FLOAT, 1.25)
                attr(operation, base + 1, FLOAT, -0.5)
                attr(operation, base + 2, DESC, conv)
                attr(operation, base + 3, DESC, weight)
                attr(operation, base + 4, DESC, input_)
                attr(operation, base + 5, DESC, tensor(grad, 13))
                ops.append(finish(operation))
            plan = select(ops, 0)
            gx, gw = torch.ones_like(x), torch.ones_like(w)
            gy = grad.cuda()
            ws = torch.empty(get(plan, 402), device="cuda", dtype=torch.uint8)
            pack = node(PACK)
            attr(pack, 1000, INT64, 11, 12, 13, 14, 15)
            attr(pack, 1001, POINTER, ptr(x), ptr(w), ptr(gy), ptr(gx), ptr(gw))
            attr(pack, 1003, POINTER, ptr(ws))
            check("BackendExecute", h, plan, finish(pack))
            close(gx, 1.25 * dx - 0.5)
            close(gw, 1.25 * dw - 0.5)
            print("Convolution graph input and filter gradients passed")
            cache = []
            for shape in ((1, 4, 7, 5), (3, 4, 9, 11), (1, 4, 7, 5)):
                sample = torch.randn(*shape)
                expected = F.conv2d(sample, b, padding=1, groups=2)
                operation = node(OP)
                attr(operation, 702, DESC, conv)
                attr(operation, 703, DESC, tensor(b, 12))
                attr(operation, 704, DESC, tensor(sample, 11))
                attr(operation, 705, DESC, tensor(expected, 13))
                plan = select([finish(operation)], 0, cache)
                ws = torch.empty(get(plan, 402), device="cuda", dtype=torch.uint8)
                x = sample.cuda()
                y = torch.empty_like(expected, device="cuda")
                pack = node(PACK)
                attr(pack, 1000, INT64, 11, 12, 13)
                attr(pack, 1001, POINTER, ptr(x), ptr(w), ptr(y))
                attr(pack, 1003, POINTER, ptr(ws))
                check("BackendExecute", h, plan, finish(pack))
                close(y, expected)
            select(
                [point(21, tensor(expected, 11), tensor(expected, 13))], 0, cache, True
            )
            print("Dynamic convolution graph specialization and cache rejection passed")
        torch.cuda.synchronize()
        print("Convolution graph execution and replay passed")


if __name__ == "__main__":
    run("--dynamic" in sys.argv)
