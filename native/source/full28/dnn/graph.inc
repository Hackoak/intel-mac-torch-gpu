// Fixed-shape operation graphs. Finalized descriptors are snapshotted
// into their parent so a plan can outlive its original graph.
#include <cstring>
#include <vector>
namespace graph {
using Kind = cudnnBackendDescriptorType_t;
using Attr = cudnnBackendAttributeName_t;
using Type = cudnnBackendAttributeType_t;
using Desc = cudnnBackendDescriptor_t;
struct Tensor {
  bool temp = false;
  size_t offset = 0;
  int64_t id = 0, alignment = 1;
  int dims[4]{}, strides[4]{};
  cudnnDataType_t dtype{};
  int rank = 4; // rank-3 tensors are stored as 4-D with a leading 1
};
// Store the two operands and the destination in dependency order.
constexpr int convForward = -1, convData = -2, convFilter = -3;
struct Operation {
  Tensor x, w, y;
  int mode = convForward;
  float scale = 1;
  cudnnConvolutionStruct conv;
  H owner = nullptr;
  float alpha = 1, beta = 0;
  size_t bytes = 0;
};
S tensor(const Tensor &, cudnnTensorStruct &);
#include "schedule.inc"
#include "graph_math.inc"
struct Node {
  Kind kind;
  unsigned mask = 0;
  bool ready = false;
  Operation op{};
  int pad[2]{}, post[2]{}, stride[2]{}, dilation[2]{};
  Schedule schedule{};
  Topology cache{};
  H cacheOwner = nullptr;
  int idCount = 0, dataCount = 0;
  std::vector<int64_t> ids;
  std::vector<void *> data;
  void *workspace = nullptr;
};
S tensor(const Tensor &t, cudnnTensorStruct &out) {
  if (t.dtype == CUDNN_DATA_INT8)
    return recordError(no);
  return cudnnSetTensorNdDescriptor(&out, t.dtype, 4, t.dims, t.strides);
}
S prepare(Operation &p, cudnnTensorStruct &x, cudnnFilterStruct &w,
          cudnnTensorStruct &y) {
  if (p.x.id == p.w.id || p.w.id == p.y.id || p.x.id == p.y.id)
    return recordError(bad);
  cudnnTensorStruct wt;
  const auto &input = p.mode == convData ? p.y : p.x;
  const auto &filter = p.mode == convData     ? p.x
                       : p.mode == convFilter ? p.y
                                              : p.w;
  const auto &output = p.mode == convForward ? p.y : p.w;
  if (tensor(input, x) != ok || tensor(filter, wt) != ok ||
      tensor(output, y) != ok)
    return recordError(no);
  static_cast<Shape &>(w) = wt;
  if (x.c % w.c)
    return recordError(bad);
  p.conv.groups = x.c / w.c;
  Plan planOut;
  auto err = plan(&x, &w, &p.conv, &y, planOut);
  if (err == ok)
    p.bytes = planOut.workspace;
  return err;
}
S finish(Node &n) {
  auto &op = n.op;
  switch (n.kind) {
  case CUDNN_BACKEND_TENSOR_DESCRIPTOR: {
    if ((n.mask & 15) != 15)
      return recordError(bad);
    cudnnTensorStruct x;
    return tensor(op.x, x);
  }
  case CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR:
    if (n.mask != 127)
      return recordError(bad);
    if (n.pad[0] != n.post[0] || n.pad[1] != n.post[1])
      return recordError(no);
    return cudnnSetConvolutionNdDescriptor(&op.conv, 2, n.pad, n.stride,
                                           n.dilation, CUDNN_CROSS_CORRELATION,
                                           CUDNN_DATA_FLOAT);
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR: {
    if (n.mask != 15)
      return recordError(bad);
    cudnnTensorStruct x, y;
    cudnnFilterStruct w;
    return prepare(op, x, w, y);
  }
  case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR:
    return validateMath(op, n.mask);
  case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
    if (op.mode < 0 || n.mask != (binary(op) ? 15u : 13u))
      return recordError(bad);
    return validatePoint(op);
  case CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR:
    if (n.mask != 1 || !n.schedule.dynamic)
      return recordError(bad);
    n.cache = n.schedule.topology();
    return ok;
  case CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR:
    if (n.mask != 1 || (n.cache.size && (n.cacheOwner != n.op.owner ||
                                         !n.schedule.specialize(n.cache))))
      return recordError(bad);
    return ok;
  case CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR:
    if (!n.schedule.size)
      return recordError(bad);
    return n.schedule.compile();
  case CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR:
    if ((n.mask & 3) != 3 || n.idCount != n.dataCount)
      return recordError(bad);
    for (int i = 0; i < n.idCount; i++) {
      if (!n.data[i])
        return recordError(bad);
      for (int j = 0; j < i; j++)
        if (n.ids[i] == n.ids[j])
          return recordError(bad);
    }
    return ok;
  case CUDNN_BACKEND_REDUCTION_DESCRIPTOR:
  case CUDNN_BACKEND_POINTWISE_DESCRIPTOR:
  case CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR:
  case CUDNN_BACKEND_ENGINE_DESCRIPTOR:
    return n.mask == 3 ? ok : recordError(bad);
  default:
    return n.mask == 1 ? ok : recordError(bad);
  }
}
S assign(Node &n, Attr key, Type type, int64_t count, const void *src) {
  auto &op = n.op;
  auto &t = op.x;
  auto integer = [&]() {
    int64_t v;
    std::memcpy(&v, src, 8);
    return v;
  };
  auto scalar = [&](Type expect) { return count == 1 && type == expect; };
  auto array = [&](int *out, int len, unsigned bit) {
    if (count != len || type != CUDNN_TYPE_INT64)
      return recordError(bad);
    auto data = static_cast<const int64_t *>(src);
    for (int i = 0; i < len; i++)
      if (data[i] < 0 || data[i] > INT_MAX)
        return recordError(bad);
    for (int i = 0; i < len; i++)
      out[i] = int(data[i]);
    n.mask |= bit;
    return ok;
  };
  auto child = [&](Kind kind) -> Node * {
    if (!scalar(CUDNN_TYPE_BACKEND_DESCRIPTOR))
      return nullptr;
    Node *sub;
    std::memcpy(&sub, src, sizeof(sub));
    return sub && sub->kind == kind && sub->ready ? sub : nullptr;
  };
  if (n.kind == CUDNN_BACKEND_TENSOR_DESCRIPTOR) {
    if (key == CUDNN_ATTR_TENSOR_IS_VIRTUAL && scalar(CUDNN_TYPE_BOOLEAN)) {
      t.temp = *static_cast<const bool *>(src);
      return ok;
    }
    if (key == CUDNN_ATTR_TENSOR_DIMENSIONS ||
        key == CUDNN_ATTR_TENSOR_STRIDES) {
      // Rank 3 [B, M, N] is stored as [1, B, M, N]; ranks must agree.
      bool dims = key == CUDNN_ATTR_TENSOR_DIMENSIONS;
      int *out = dims ? t.dims : t.strides;
      if (count != 3)
        return array(out, 4, dims ? 1 : 2);
      int tmp[3];
      auto err = array(tmp, 3, dims ? 1 : 2);
      if (err != ok)
        return err;
      out[0] = dims ? 1 : tmp[0] * (t.dims[1] ? t.dims[1] : 1);
      std::copy_n(tmp, 3, out + 1);
      t.rank = 3;
      return ok;
    }
    if (key == CUDNN_ATTR_TENSOR_UNIQUE_ID && scalar(CUDNN_TYPE_INT64)) {
      t.id = integer();
      n.mask |= 4;
      return ok;
    }
    if (key == CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT && scalar(CUDNN_TYPE_INT64)) {
      auto v = integer();
      if (v < 1 || (v & (v - 1)))
        return recordError(bad);
      t.alignment = v;
      return ok;
    }
    if (key == CUDNN_ATTR_TENSOR_DATA_TYPE && scalar(CUDNN_TYPE_DATA_TYPE)) {
      std::memcpy(&t.dtype, src, sizeof(t.dtype));
      n.mask |= 8;
      return ok;
    }
  }
  if (n.kind == CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR) {
    if (key == CUDNN_ATTR_CONVOLUTION_DILATIONS)
      return array(n.dilation, 2, 1);
    if (key == CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES)
      return array(n.stride, 2, 2);
    if (key == CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS)
      return array(n.pad, 2, 4);
    if (key == CUDNN_ATTR_CONVOLUTION_POST_PADDINGS)
      return array(n.post, 2, 8);
    if (key == CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS &&
        scalar(CUDNN_TYPE_INT64) && integer() == 2) {
      n.mask |= 16;
      return ok;
    }
    if (key == CUDNN_ATTR_CONVOLUTION_COMP_TYPE &&
        scalar(CUDNN_TYPE_DATA_TYPE) &&
        *(const cudnnDataType_t *)src == CUDNN_DATA_FLOAT) {
      n.mask |= 32;
      return ok;
    }
    if (key == CUDNN_ATTR_CONVOLUTION_CONV_MODE &&
        scalar(CUDNN_TYPE_CONVOLUTION_MODE) &&
        *(const cudnnConvolutionMode_t *)src == CUDNN_CROSS_CORRELATION) {
      n.mask |= 64;
      return ok;
    }
  }
  auto assignConv = [&](int mode, Attr desc, Attr alpha, Attr beta, Attr first,
                        Attr second, Attr destination) -> S {
    op.mode = mode;
    if (key == desc) {
      auto sub = child(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
      if (!sub)
        return recordError(bad);
      op.conv = sub->op.conv;
      n.mask |= 8;
      return ok;
    }
    if ((key == alpha || key == beta) && scalar(CUDNN_TYPE_FLOAT)) {
      std::memcpy(key == alpha ? &op.alpha : &op.beta, src, sizeof(float));
      return ok;
    }
    if (auto sub = child(CUDNN_BACKEND_TENSOR_DESCRIPTOR)) {
      if (key == first) {
        op.x = sub->op.x;
        n.mask |= 1;
      } else if (key == second) {
        op.w = sub->op.x;
        n.mask |= 2;
      } else if (key == destination) {
        op.y = sub->op.x;
        n.mask |= 4;
      } else
        return recordError(no);
      return ok;
    }
    return recordError(bad);
  };
  switch (n.kind) {
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
    return assignConv(convForward,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y);
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
    return assignConv(convData,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX);
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
    return assignConv(convFilter,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
                      CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW);
  default:
    break;
  }
  if (n.kind == CUDNN_BACKEND_MATMUL_DESCRIPTOR ||
      n.kind == CUDNN_BACKEND_REDUCTION_DESCRIPTOR) {
    bool mm = n.kind == CUDNN_BACKEND_MATMUL_DESCRIPTOR;
    if (key == (mm ? CUDNN_ATTR_MATMUL_COMP_TYPE
                   : CUDNN_ATTR_REDUCTION_COMP_TYPE) &&
        scalar(CUDNN_TYPE_DATA_TYPE) &&
        *(const cudnnDataType_t *)src == CUDNN_DATA_FLOAT) {
      if (mm)
        op.mode = tinyMatmul;
      n.mask |= mm ? 1 : 2;
      return ok;
    }
    if (!mm && key == CUDNN_ATTR_REDUCTION_OPERATOR &&
        scalar(CUDNN_TYPE_REDUCTION_OPERATOR_TYPE)) {
      switch (*(const cudnnReduceTensorOp_t *)src) {
      case CUDNN_REDUCE_TENSOR_ADD:
        op.mode = tinySum;
        break;
      case CUDNN_REDUCE_TENSOR_MAX:
        op.mode = tinyMax;
        break;
      case CUDNN_REDUCE_TENSOR_AVG:
        op.mode = tinyMean;
        break;
      default:
        return recordError(no);
      }
      n.mask |= 1;
      return ok;
    }
  }
  if (n.kind == CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR ||
      n.kind == CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR) {
    bool mm = n.kind == CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR;
    if (key == (mm ? CUDNN_ATTR_OPERATION_MATMUL_DESC
                   : CUDNN_ATTR_OPERATION_REDUCTION_DESC)) {
      auto cfg = child(mm ? CUDNN_BACKEND_MATMUL_DESCRIPTOR
                          : CUDNN_BACKEND_REDUCTION_DESCRIPTOR);
      if (!cfg)
        return recordError(bad);
      op.mode = cfg->op.mode;
      n.mask |= 8;
      return ok;
    }
    if (auto sub = child(CUDNN_BACKEND_TENSOR_DESCRIPTOR)) {
      if (key == (mm ? CUDNN_ATTR_OPERATION_MATMUL_ADESC
                     : CUDNN_ATTR_OPERATION_REDUCTION_XDESC)) {
        op.x = sub->op.x;
        n.mask |= 1;
        return ok;
      }
      if (mm && key == CUDNN_ATTR_OPERATION_MATMUL_BDESC) {
        op.w = sub->op.x;
        n.mask |= 2;
        return ok;
      }
      if (key == (mm ? CUDNN_ATTR_OPERATION_MATMUL_CDESC
                     : CUDNN_ATTR_OPERATION_REDUCTION_YDESC)) {
        op.y = sub->op.x;
        n.mask |= 4;
        return ok;
      }
    }
  }
  if (n.kind == CUDNN_BACKEND_POINTWISE_DESCRIPTOR) {
    if (key == CUDNN_ATTR_POINTWISE_MATH_PREC && scalar(CUDNN_TYPE_DATA_TYPE) &&
        *(const cudnnDataType_t *)src == CUDNN_DATA_FLOAT) {
      n.mask |= 2;
      return ok;
    }
    if (key == CUDNN_ATTR_POINTWISE_MODE && scalar(CUDNN_TYPE_POINTWISE_MODE)) {
      int v = *(const cudnnPointwiseMode_t *)src;
      if (v != CUDNN_POINTWISE_RELU_FWD && v != CUDNN_POINTWISE_IDENTITY &&
          v != CUDNN_POINTWISE_DIV && v != CUDNN_POINTWISE_SUB &&
          v != CUDNN_POINTWISE_EXP && v != CUDNN_POINTWISE_TANH_FWD &&
          v != CUDNN_POINTWISE_SIGMOID_FWD && v != CUDNN_POINTWISE_GELU_FWD &&
          v != CUDNN_POINTWISE_SQRT && v != CUDNN_POINTWISE_ADD &&
          v != CUDNN_POINTWISE_MUL)
        return recordError(no);
      op.mode = v;
      n.mask |= 1;
      return ok;
    }
  }
  if (n.kind == CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR) {
    if (key == CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR) {
      auto pw = child(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
      if (!pw)
        return recordError(bad);
      op.mode = pw->op.mode;
      n.mask |= 8;
      return ok;
    }
    if (key == CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1 &&
        scalar(CUDNN_TYPE_FLOAT)) {
      std::memcpy(&op.alpha, src, 4);
      return ok;
    }
    if (key == CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2 &&
        scalar(CUDNN_TYPE_FLOAT)) {
      std::memcpy(&op.scale, src, 4);
      return ok;
    }
    if (auto sub = child(CUDNN_BACKEND_TENSOR_DESCRIPTOR)) {
      if (key == CUDNN_ATTR_OPERATION_POINTWISE_XDESC) {
        op.x = sub->op.x;
        n.mask |= 1;
        return ok;
      }
      if (key == CUDNN_ATTR_OPERATION_POINTWISE_BDESC) {
        op.w = sub->op.x;
        n.mask |= 2;
        return ok;
      }
      if (key == CUDNN_ATTR_OPERATION_POINTWISE_YDESC) {
        op.y = sub->op.x;
        n.mask |= 4;
        return ok;
      }
    }
  }
  if (n.kind == CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR &&
      key == CUDNN_ATTR_OPERATIONGRAPH_OPS) {
    if (type != CUDNN_TYPE_BACKEND_DESCRIPTOR || count > INT_MAX / 3)
      return recordError(no);
    Schedule schedule;
    schedule.dynamic = n.schedule.dynamic;
    schedule.size = count;
    schedule.ops.resize(count);
    for (int i = 0; i < count; i++) {
      auto item = static_cast<Node *>(((const Desc *)src)[i]);
      if (!item || !item->ready ||
          (item->kind !=
               CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR &&
           item->kind !=
               CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR &&
           item->kind !=
               CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR &&
           item->kind != CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR &&
           item->kind != CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR &&
           item->kind != CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR))
        return recordError(bad);
      schedule.ops[i] = item->op;
    }
    n.schedule = std::move(schedule);
    return ok;
  }
  if (n.kind == CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR &&
      key == CUDNN_ATTR_ENGINEHEUR_MODE && scalar(CUDNN_TYPE_HEUR_MODE)) {
    int mode = *(const cudnnBackendHeurMode_t *)src;
    if (mode < 0 || mode >= CUDNN_HEUR_MODES_COUNT)
      return recordError(bad);
    n.mask |= 2;
    return ok;
  }
  if (n.kind == CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR) {
    if (key == CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS && type == CUDNN_TYPE_INT64 &&
        count <= INT_MAX) {
      n.ids.resize(count);
      n.idCount = count;
      std::memcpy(n.ids.data(), src, count * sizeof(int64_t));
      n.mask |= 1;
      return ok;
    }
    if (key == CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS &&
        type == CUDNN_TYPE_VOID_PTR && count <= INT_MAX) {
      n.data.resize(count);
      n.dataCount = count;
      std::memcpy(n.data.data(), src, count * sizeof(void *));
      n.mask |= 2;
      return ok;
    }
    if (key == CUDNN_ATTR_VARIANT_PACK_WORKSPACE &&
        scalar(CUDNN_TYPE_VOID_PTR)) {
      std::memcpy(&n.workspace, src, sizeof(void *));
      n.mask |= 4;
      return ok;
    }
  }
  if ((n.kind == CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR &&
       key == CUDNN_ATTR_OPERATIONGRAPH_HANDLE) ||
      (n.kind == CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR &&
       key == CUDNN_ATTR_EXECUTION_PLAN_HANDLE)) {
    if (!scalar(CUDNN_TYPE_HANDLE))
      return recordError(bad);
    H h;
    std::memcpy(&h, src, sizeof(h));
    if (!h || (op.owner && op.owner != h))
      return recordError(bad);
    op.owner = h;
    return ok;
  }
  if (n.kind == CUDNN_BACKEND_ENGINE_DESCRIPTOR &&
      key == CUDNN_ATTR_ENGINE_GLOBAL_INDEX && scalar(CUDNN_TYPE_INT64) &&
      integer() == 0) {
    n.mask |= 2;
    return ok;
  }
  if (n.kind == CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR &&
      key == CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED &&
      scalar(CUDNN_TYPE_BOOLEAN)) {
    n.schedule.dynamic = *static_cast<const bool *>(src);
    return ok;
  }
  if (n.kind == CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR &&
      key == CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE) {
    auto cached = child(CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR);
    if (!cached)
      return recordError(bad);
    n.cache = cached->cache;
    n.cacheOwner = cached->op.owner;
    return ok;
  }
  Node *sub = nullptr;
  if (n.kind == CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR &&
      key == CUDNN_ATTR_KERNEL_CACHE_OPERATION_GRAPH)
    sub = child(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  if (n.kind == CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR &&
      key == CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH)
    sub = child(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  if (n.kind == CUDNN_BACKEND_ENGINE_DESCRIPTOR &&
      key == CUDNN_ATTR_ENGINE_OPERATION_GRAPH)
    sub = child(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  if (n.kind == CUDNN_BACKEND_ENGINECFG_DESCRIPTOR &&
      key == CUDNN_ATTR_ENGINECFG_ENGINE)
    sub = child(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
  if (n.kind == CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR &&
      key == CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)
    sub = child(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
  if (!sub)
    return recordError(no);
  auto owner = op.owner;
  if (owner && sub->op.owner && owner != sub->op.owner)
    return recordError(bad);
  n.schedule = sub->schedule;
  op = sub->op;
  if (owner)
    op.owner = owner;
  n.mask |= 1;
  return ok;
}
} // namespace graph
extern "C" {
S cudnnBackendCreateDescriptor(graph::Kind kind, graph::Desc *result) {
  if (!result)
    return recordError(bad);
  switch (kind) {
  case CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR:
  case CUDNN_BACKEND_MATMUL_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
  case CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR:
  case CUDNN_BACKEND_REDUCTION_DESCRIPTOR:
  case CUDNN_BACKEND_POINTWISE_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
  case CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR:
  case CUDNN_BACKEND_TENSOR_DESCRIPTOR:
  case CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
  case CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR:
  case CUDNN_BACKEND_ENGINE_DESCRIPTOR:
  case CUDNN_BACKEND_ENGINECFG_DESCRIPTOR:
  case CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR:
  case CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR:
    break;
  default:
    return recordError(no);
  }
  *result = new (std::nothrow) graph::Node{kind};
  return *result ? ok : recordError(CUDNN_STATUS_ALLOC_FAILED);
}
S cudnnBackendDestroyDescriptor(graph::Desc d) {
  delete static_cast<graph::Node *>(d);
  return ok;
}
S cudnnBackendSetAttribute(graph::Desc d, graph::Attr attr, graph::Type type,
                           int64_t count, const void *src) try {
  auto node = static_cast<graph::Node *>(d);
  if (!node || !src || node->ready || count <= 0)
    return recordError(bad);
  return graph::assign(*node, attr, type, count, src);
} catch (const std::bad_alloc &) {
  return recordError(CUDNN_STATUS_ALLOC_FAILED);
}
S cudnnBackendFinalize(graph::Desc d) try {
  auto node = static_cast<graph::Node *>(d);
  if (!node || node->ready)
    return recordError(bad);
  auto err = graph::finish(*node);
  node->ready = err == ok;
  return err;
} catch (const std::bad_alloc &) {
  return recordError(CUDNN_STATUS_ALLOC_FAILED);
}
S cudnnBackendGetAttribute(graph::Desc d, graph::Attr key, graph::Type type,
                           int64_t requested, int64_t *count, void *out) try {
  auto node = static_cast<graph::Node *>(d);
  int64_t ignored;
  if (!count)
    count = &ignored;
  if (!node || !node->ready || requested < 0)
    return recordError(bad);
  // Engine zero has no tunable knobs or optional notes. Frontend callers
  // may query these empty lists with a nonzero capacity but no output.
  const auto kind = node->kind;
  if ((kind == CUDNN_BACKEND_ENGINE_DESCRIPTOR &&
       ((key == CUDNN_ATTR_ENGINE_NUMERICAL_NOTE &&
         type == CUDNN_TYPE_NUMERICAL_NOTE) ||
        (key == CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE &&
         type == CUDNN_TYPE_BEHAVIOR_NOTE) ||
        (key == CUDNN_ATTR_ENGINE_KNOB_INFO &&
         type == CUDNN_TYPE_BACKEND_DESCRIPTOR))) ||
      (kind == CUDNN_BACKEND_ENGINECFG_DESCRIPTOR &&
       key == CUDNN_ATTR_ENGINECFG_KNOB_CHOICES &&
       type == CUDNN_TYPE_BACKEND_DESCRIPTOR)) {
    *count = 0;
    return ok;
  }
  if (requested && !out)
    return recordError(bad);
  if (type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
    graph::Kind target;
    if (kind == CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR &&
        key == CUDNN_ATTR_ENGINEHEUR_RESULTS)
      target = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
    else if (kind == CUDNN_BACKEND_ENGINECFG_DESCRIPTOR &&
             key == CUDNN_ATTR_ENGINECFG_ENGINE)
      target = CUDNN_BACKEND_ENGINE_DESCRIPTOR;
    else if (kind == CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR &&
             key == CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG)
      target = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
    else
      return recordError(no);
    *count = 1;
    if (!requested)
      return ok;
    auto child = static_cast<graph::Node *>(*static_cast<graph::Desc *>(out));
    if (!child || child->ready || child->kind != target)
      return recordError(bad);
    child->schedule = node->schedule;
    child->op = node->op;
    child->mask = target == CUDNN_BACKEND_ENGINE_DESCRIPTOR ? 3 : 1;
    child->ready = true;
    return ok;
  }
  if (type != CUDNN_TYPE_INT64)
    return recordError(no);
  int64_t value;
  if (kind == CUDNN_BACKEND_ENGINE_DESCRIPTOR &&
      key == CUDNN_ATTR_ENGINE_GLOBAL_INDEX)
    value = 0;
  else if (node->kind == CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR &&
           key == CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT)
    value = 1;
  else if ((node->kind == CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR &&
            key == CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE) ||
           (node->kind == CUDNN_BACKEND_ENGINECFG_DESCRIPTOR &&
            key == CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE))
    value = node->schedule.bytes;
  else
    return recordError(no);
  *count = 1;
  if (requested)
    std::memcpy(out, &value, sizeof(value));
  return ok;
} catch (const std::bad_alloc &) {
  return recordError(CUDNN_STATUS_ALLOC_FAILED);
}
S cudnnBackendExecute(H h, graph::Desc planDesc, graph::Desc variant) try {
  auto plan = static_cast<graph::Node *>(planDesc),
       pack = static_cast<graph::Node *>(variant);
  if (!h || !plan || !pack || !plan->ready || !pack->ready ||
      plan->kind != CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR ||
      pack->kind != CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)
    return recordError(bad);
  const auto &schedule = plan->schedule;
  if ((plan->op.owner && plan->op.owner != h) ||
      (schedule.bytes && !pack->workspace))
    return recordError(bad);
  std::vector<void *> ptr(schedule.used);
  int external = 0;
  for (int i = 0; i < schedule.used; i++) {
    auto &t = schedule.tensors[i];
    if (t.temp)
      ptr[i] = static_cast<char *>(pack->workspace) + t.offset;
    else {
      external++;
      for (int j = 0; j < pack->idCount; j++)
        if (pack->ids[j] == t.id)
          ptr[i] = pack->data[j];
    }
    if (!ptr[i] || uintptr_t(ptr[i]) % t.alignment)
      return recordError(bad);
  }
  if (external != pack->idCount)
    return recordError(bad);
  for (int step = 0; step < schedule.size; step++) {
    auto o = schedule.ops[schedule.order[step]];
    auto src = ptr[schedule.find(o.x.id)], dst = ptr[schedule.find(o.y.id)];
    auto rhs = graph::binary(o) ? ptr[schedule.find(o.w.id)] : nullptr;
    cudnnTensorStruct x, y;
    S err;
    if (o.mode < 0) {
      cudnnFilterStruct w;
      err = graph::prepare(o, x, w, y);
      if (err != ok)
        return err;
      auto direction = o.mode == graph::convData     ? Data
                       : o.mode == graph::convFilter ? Filter
                                                     : Forward;
      err = launch(direction, h, &x, &w, &o.conv, &y, 0, pack->workspace,
                   o.bytes, &o.alpha, &o.beta, src, rhs, dst);
    } else {
      graph::tensor(o.x, x);
      if (rhs)
        graph::tensor(o.w, y);
      cudnnTensorStruct output;
      graph::tensor(o.y, output);
      err =
          pointwise(h, {x, y, output, o.mode, o.alpha, o.scale}, src, rhs, dst);
    }
    if (err != ok)
      return recordError(err);
  }
  return ok;
} catch (const std::bad_alloc &) {
  return recordError(CUDNN_STATUS_ALLOC_FAILED);
}
}
