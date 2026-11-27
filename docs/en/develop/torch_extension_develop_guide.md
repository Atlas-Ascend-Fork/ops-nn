# Developing Custom NPU Operators Using Ascend C and PyTorch Extension

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-17T11:50:21.726Z pushedAt=2026-11-18T02:41:59.407Z nl=2 -->

## Overview

This document describes how to develop custom NPU operators using Ascend C and [PyTorch Extension](https://docs.pytorch.org/tutorials/extension.html). Through the PyTorch Extension mechanism, operators developed with Ascend C can be packaged into extension packages callable by PyTorch, providing a usage experience consistent with native PyTorch operations.

**Key advantages:**

- **Single deliverable:** One file completes operator development and PyTorch framework adaptation.
- **Efficient invocation:** The `<<<>>>` syntax is used to launch kernel functions, making the process simple and efficient.
- **PyTorch integration:** After installation, NPU operators can be called in the same way as PyTorch operations.

## Environment Requirements

- First complete the basic environment setup by referring to [Environment Deployment](../install/quick_install.md), and note the versions of the following base library dependencies.
- Python >= 3.8.0
- gcc >= 9.4.0
- PyTorch >= 2.6.0
- Matching version of [TorchNPU](https://gitcode.com/Ascend/pytorch/releases)

## Operator Development Process

### Operator Directory Structure

Create the operator under the `ops-nn/experimental` directory. The directory structure is as follows:

```text
experimental/
└── ${op_class}/                # Operator type directory
    └── ${op_name}/             # Operator name directory
        ├── tests/              # Test file directory (optional)
        ├── ${dirs}/            # Custom directory (optional)
        ├── ${op_name}.cpp      # Operator implementation file
        ├── ${op_name}.py       # Python interface file (optional)
        └── CMakeLists.txt      # Compilation configuration file
```

### Operator Implementation File

The operator implementation file must contain the following four parts:

1. **Operator Schema registration**
2. **Operator Meta Function implementation (InferShape + InferDtype)**
3. **Operator Kernel implementation (Ascend C)**
4. **Operator NPU call implementation**

The sample code is as follows:

```cpp
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include <type_traits>

namespace ascend_ops {
namespace Add {

/**
 * Operator Schema registration
 * Tell the PyTorch framework that such an operator exists
 */
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("add(Tensor x, Tensor y) -> Tensor");
}

/**
 * Operator Meta Function implementation
 * Infer the output shape and dtype from the input
 */
torch::Tensor add_meta(const torch::Tensor &x, const torch::Tensor &y)
{
    TORCH_CHECK(x.sizes() == y.sizes(), "The shapes of x and y must be the same.");
    auto z = torch::empty_like(x);
    return z;
}

/**
 * Register the Meta Function implementation
 */
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("add", add_meta);
}

/**
 * NPU operator Kernel implementation
 * Written using the Ascend C API
 */
template <typename T>
__global__ __aicore__ void add_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR z, int64_t totalLength, int64_t blockLength, uint32_t tileSize)
{
    // Kernel implementation code
}

/**
 * Operator NPU call implementation
 * For the specific implementation, refer to the (./examples/fast_kernel_launch_example/csrc/add/ascend910b/add.cpp) file
 */
torch::Tensor add_npu(const torch::Tensor &x, const torch::Tensor &y)
{
    const c10::OptionalDeviceGuard guard(x.device());
    auto z = add_meta(x, y);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    int64_t totalLength, numBlocks, blockLength, tileSize;
    totalLength = x.numel();
    std::tie(numBlocks, blockLength, tileSize) = calc_tiling_params(totalLength);
    auto x_ptr = (GM_ADDR)x.data_ptr();
    auto y_ptr = (GM_ADDR)y.data_ptr();
    auto z_ptr = (GM_ADDR)z.data_ptr();
    auto acl_call = [=]() -> int {
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "add_npu",
            AT_DISPATCH_CASE(torch::kFloat32, [&] {
                using scalar_t = float;
                add_kernel<scalar_t><<<numBlocks, nullptr, stream>>>(x_ptr, y_ptr, z_ptr, totalLength, blockLength, tileSize);
            })
            AT_DISPATCH_CASE(torch::kFloat16, [&] {
                using scalar_t = half;
                add_kernel<scalar_t><<<numBlocks, nullptr, stream>>>(x_ptr, y_ptr, z_ptr, totalLength, blockLength, tileSize);
            })
        );
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("Add", acl_call);
    return z;
}

/**
 * Register the NPU call implementation
 */
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("add", add_npu);
}

}  // namespace Add
}  // namespace ascend_ops
```

### CMakeLists.txt Configuration

Create the `CMakeLists.txt` file under the operator name directory:

```cmake
add_sources()
# To specify a custom source file list, use add_sources("file1.cpp;file2.cpp")
```

## Compilation and Packaging

### Install Dependencies

```bash
pip install build pyyaml "numpy<2" pytest
```

### Compilation Command

Run the following command under the `ops-nn` directory to compile and package:

```bash
bash build.sh --pkg --experimental --soc=${soc} --ops=${ops}
```

**Parameters:**

- `--pkg`: Packaging mode
- `--experimental`: Compile operators under the experimental directory
- `--soc`: Specify the NPU architecture (optional). The default is `ascend910b`. Currently supported: `ascend910b, ascend910_93, ascend950`
- `--ops`: Specify the list of operators to compile (optional). Separate multiple operators with commas.

**Example:**

```bash
# Compile all experimental operators using the default architecture ascend910b
bash build.sh --pkg --experimental

# Compile specified operators
bash build.sh --pkg --experimental --ops=add,mul

# Specify the NPU architecture
bash build.sh --pkg --experimental --soc=ascend910b
```

### Compilation Output

After successful compilation, a whl package is generated under the `build_out` directory. The file name format is:

```bash
ascend_ops_nn-1.0.0-${python_version}-abi3-${arch}.whl
```

Where:

- `${python_version}`: Python version (for example, cp38 indicates Python 3.8)
- `${arch}`: CPU architecture

## Installation and Use

### whl Package Installation

```bash
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

### Operator Call

After installation, NPU operators can be called in the same way as native PyTorch operations:

```python
import torch
import torch_npu
import ascend_ops_nn

# Initialize NPU data
x = torch.randn(10, 32, dtype=torch.float32).npu()
y = torch.randn(10, 32, dtype=torch.float32).npu()

# Call the custom NPU operator
result = torch.ops.ascend_ops_nn.add(x, y)

# Verify the result
cpu_x = x.cpu()
cpu_y = y.cpu()
cpu_result = cpu_x + cpu_y

assert torch.allclose(cpu_result, result.cpu(), rtol=1e-6)
print("Verification succeeded!")
```
