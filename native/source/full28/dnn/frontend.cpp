// Exercise the actual frontend shipped with the pinned PyTorch checkout.
#include <cudnn_frontend.h>
#include <iostream>
namespace fe = cudnn_frontend;

extern "C" int run_graph(cudnnHandle_t h, void *x, void *w, void *y,
                         void *workspace, int64_t capacity) try {
  auto tensor = [](int64_t id, int64_t c, int64_t n) {
    int64_t dims[]{1, c, n, n}, strides[]{c * n * n, n * n, n, 1};
    return fe::TensorBuilder()
        .setDim(4, dims)
        .setStride(4, strides)
        .setId(id)
        .setAlignment(4)
        .setDataType(CUDNN_DATA_FLOAT)
        .build();
  };
  auto input = tensor(1, 1, 5), filter = tensor(2, 1, 3),
       output = tensor(3, 1, 3);
  int64_t pad[]{0, 0}, stride[]{1, 1};
  auto conv = fe::ConvDescBuilder()
                  .setComputeType(CUDNN_DATA_FLOAT)
                  .setMathMode(CUDNN_CROSS_CORRELATION)
                  .setSpatialDimCount(2)
                  .setSpatialStride(2, stride)
                  .setDilation(2, stride)
                  .setPrePadding(2, pad)
                  .setPostPadding(2, pad)
                  .build();
  auto op = fe::OperationBuilder(
                CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR)
                .setxDesc(input)
                .setwDesc(filter)
                .setyDesc(output)
                .setcDesc(conv)
                .setAlpha(1.f)
                .setBeta(0.f)
                .build();
  fe::Operation const *ops[]{&op};
  auto graph = fe::OperationGraphBuilder()
                   .setHandle(h)
                   .setOperationGraph(1, ops)
                   .build();
  auto heur = fe::EngineHeuristicsBuilder()
                  .setOperationGraph(graph)
                  .setHeurMode(CUDNN_HEUR_MODE_INSTANT)
                  .build();
  auto &configs = heur.getEngineConfig(heur.getEngineConfigCount());
  auto plan = fe::ExecutionPlanBuilder()
                  .setHandle(h)
                  .setEngineConfig(configs.at(0), graph.getTag())
                  .build();
  if (plan.getWorkspaceSize() <= 0 || plan.getWorkspaceSize() > capacity)
    return -2;
  int64_t ids[]{1, 2, 3};
  void *data[]{x, w, y};
  auto pack = fe::VariantPackBuilder()
                  .setDataPointers(3, data)
                  .setUids(3, ids)
                  .setWorkspacePointer(workspace)
                  .build();
  return cudnnBackendExecute(h, plan.get_raw_desc(), pack.get_raw_desc());
} catch (std::exception const &e) {
  std::cerr << e.what() << std::endl;
  return -1;
}
