# Documentation Center

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-18T08:04:11.850Z pushedAt=2026-11-18T08:12:05.341Z nl=2 -->

## Directory Structure

The `docs` directory structure is described as follows:

```text
├── zh
  ├── context                            # Common documents, such as terms and basic concepts
  ├── debug                              # Operator debugging guide document
  │   ├── op_debug_prof.md
  │   ├── ...
  ├── develop                            # Operator development guide document
  │   ├── aicore_develop_guide.md
  │   ├── aicpu_develop_guide.md
  │   ├── ...
  ├── figures                            # Image directory
  ├── install                            # Environment installation and compilation guide document
  │   ├── build.md
  │   ├── compile.md
  │   ├── quick_install.md
  │   └── ...
  ├── invocation                         # Operator call guide document (including aclnn call, graph mode call, etc.)
  │   ├── quick_op_invocation.md
  │   ├── ...
  ├── menu_aclnn_api.md                  # Full aclnn API index file
  ├── menu_torch_api.md                  # Full torch_extension API index file
  ├── op_api_list.md                     # aclnn API list
  ├── op_list.md                         # Full operator list
  └── torch_api_list.md                  # torch_extension API list
├── CONTRIBUTING_DOCS.md                 # Document contribution description
├── QUICKSTART.md                        # Quick start
└── README.md
```

## Advanced Tutorials

### Guide Documentation

| Documentation                                                         | Description                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| [Build from Source Code](en/install/compile.md)                        | Introduces different source code build methods and verification methods in online/offline scenarios.          |
| [Operator Call](en/invocation/quick_op_invocation.md)         | Introduces the method of calling operator examples and different operator call methods (such as PyTorch/aclnn/graph). |
| [Standard Operator Development](en/develop/aicore_develop_guide.md)       | Introduces how to define operator prototypes and implement Tiling and Kernel based on the standard project. Such operators are called "standard operators".<br>Standard operators support aclnn and graph mode calls. |
| [Simple Operator Development](../examples/fast_kernel_launch_example/README.md) | Introduces how to implement fast_kernel_launch based on the simple project, that is, the `<<<>>>` method. Such operators are called "simple operators".<br>Simple operators support only PyTorch calls. |
| [Operator Debugging and Tuning](en/debug/op_debug_prof.md)                    | Introduces common operator function debugging and performance tuning methods (such as data collection and simulation pipeline). |
| [Standard Operator Development (HarmonyOS)](https://gitcode.com/cann/cann-recipes-harmony-infer/blob/master/docs/en/ascend_ops_guide.md)                    | Introduces how to implement the development and debugging of standard operators based on Kirin AI hardware. |

### API Documentation

| Documentation        | Description                  |
| ----------------------- | ---------------------- |
| [Operator List](en/op_list.md)                        | Introduces the list of all operators included in the project.                                 |
| [aclnn API List](en/op_api_list.md)               | Introduces the list of aclnn APIs for all operators included in the project. To facilitate calling operators on the Host side, C language APIs, that is, APIs with the aclnn prefix, are provided. |
| [PyTorch API List](en/torch_api_list.md) | Introduces the torch_extension API list provided by the project. It bridges PyTorch and aclnn APIs through JIT compilation, and supports the TorchAir graph mode through GE Converter. |

### Tool Documentation

| Documentation        | Description                  |
| ----------------------- | ---------------------- |
| [Simulator Simulation Tool](en/debug/npu_sim.md) | A SoC-level simulation tool for operator development scenarios, used to analyze the precision and performance data of AI tasks running on the AI simulator at each stage. |

### More Documentation

- Example documents: Refer to the operator examples in the [cann-samples](https://gitcode.com/cann/cann-samples) repository.
- Practice documents: **Under construction**. Please visit the project wiki to perform a search.

  |Practice topic|Example|
  |----|----|
  |Operator performance optimization|[MatMul Operator Performance Optimization Practice and Effect Analysis](https://gitcode.com/cann/ops-nn/wiki/MatMul%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B8%8E%E6%95%88%E6%9E%9C%E5%88%86%E6%9E%90.md)|
  |Operator performance optimization|[MatMul Operator VCV Performance Optimization Practice and Effect Analysis](https://gitcode.com/cann/ops-nn/wiki/MatMul%E7%AE%97%E5%AD%90VCV%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E8%B7%B5%E4%B8%8E%E6%95%88%E6%9E%9C%E5%88%86%E6%9E%90.md)|

- FAQ documents: **Under construction**. Please visit the project wiki to perform a search.

## Appendix

| Documentation                                | Description                                                         |
| ----------------------------------- | ------------------------------------------------------------ |
| [Operator Basic Concepts](en/context/basic_concept.md) | Introduces basic concepts and terminology in the operator domain, such as quantization/sparsity, data types, and data formats. |
| [build Parameter Description](en/install/build.md)   | Introduces the functions and values of the build.sh parameters in this project, including source code compilation, operator call, and debugging. |
