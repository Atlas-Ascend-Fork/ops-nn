# build Parameters

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-17T11:50:56.333Z pushedAt=2026-11-18T02:41:59.414Z nl=2 -->

## Introduction

build.sh is the build script of this project. By default, it is located in the project root directory. It automatically compiles, links, and configures the source code, and finally generates executable files, library files, or other target files that can be installed or run directly. Specifically, the script implements multiple functions by configuring different parameters, including building multiple target libraries (such as libophost_nn.so), compiling operator packages, and running unit tests.

## Usage

1. **Configure environment variables**

   Refer to [Environment Deployment](./quick_install.md) to complete the basic environment setup.

   ```bash
   # Install to the default path, using the root user as an example
   source /usr/local/Ascend/cann/set_env.sh
   ```

2. **Build command format**

   Take the command for compiling an operator package as an example. The format is as follows, where `--vendor_name` and `--ops` are optional in this scenario.

   ```bash
   bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}]
   ```

   For the meanings of all parameters, see the Parameters section below. Select appropriate parameters based on the actual situation.

## Parameters

build.sh supports multiple functions. Run the following command to view all function parameters.

```bash
bash build.sh --help
```

| Name              | Required/Optional  | Description                                                                        |
|------------------|--------|-----------------------------------------------------------------------------|
| -j${n}           | Optional     | Specifies the number of compilation threads. ${n} is the specific number of threads. The default value is the number of CPU cores (for example, -j8). If the specified number of threads exceeds the number of CPU cores, it is automatically adjusted to the number of CPU cores.   |
| -v               | Optional     | Outputs detailed process information during compilation (equivalent to adding VERBOSE=1 to the make compilation command).                               |
| -O${n}           | Optional     | Specifies the compilation optimization level. Supports O0/O1/O2/O3 (for example, -O3). ${n} is the optimization level identifier.                                |
| -u               | Optional     | Enables the unit test (UT) compilation mode and compiles all UT targets.                                                    |
| --help, -h       | Optional     | Prints the script help information.                                                               |
| --ops            | Optional     | Specifies the operators to be compiled, for example, mat_mul_v3,mse_loss. Multiple operators are separated by commas ",". Cannot be used together with --ophost, --opapi, or --opgraph (in -u unit test mode it can be combined with --ops to build the UT of the specified operators only). |
| --soc            | Optional     | Specifies the NPU model. Each compilation supports only one NPU model.                                                   |
| --jit            | Optional     | In static graph scenarios, when compiling the entire package `cann-${soc_name}-ops-nn_${cann_version}_linux-${arch}.run`, the operator binary files do not need to be compiled (the graph runtime compiles them online). Configure this option to improve compilation speed. |
| --static         | Optional     | After configuration, generates static library files, including libcann_nn_static.a and aclnn API header files. Used with --pkg to generate a static library package.|
| --vendor_name    | Optional     | Specifies the name of the custom operator package. The default value is custom.                                                   |
| --build-type     | Optional     | Enables debug mode. Optional types: Release/Debug. The default is Release. When the value is Debug, it cannot be used together with --mssanitizer, --oom, or --dump_cce.         |
| --cov            | Optional     | Enables unit test code coverage statistics (must be used together with -u). Uses lcov to generate the coverage report.                                                         |
| --noexec         | Optional     | Only compiles the unit test binary files and does not automatically run the compiled UT executable files.                                              |
| --opkernel       | Optional     | Compiles the binary kernel.                                                     |
| --pkg            | Optional     | Generates the installation package. Cannot be used together with -u (UT mode), --ophost, --opapi, or --opgraph.                           |
| --pkg-type       | Optional     | Specifies the packaging type. Values: run/rpm/deb/all. The default value is run. Can be used only together with --pkg.                                  |
| --asan           | Optional     | Enables the host-side ASAN (AddressSanitizer) memory detection function.                                           |
| --valgrind       | Optional     | Uses valgrind to run unit tests for memory detection (must be used together with -u). After it is enabled, ASAN and --noexec are disabled.                                                              |
| --make_clean     | Optional     | Performs basic cleanup (cleans compilation artifacts). The script exits after execution.                                          |
| --make_clean_all | Optional     | Performs full cleanup (deletes all compilation-related files). The script exits after execution.                                   |
| --ccache         | Optional     | Enables or disables ccache compilation acceleration. Values: on/off/true/false/disable. The default is on.                                |
| --tfplugin       | Optional     | Compiles the liboptf_plugin_nn.so library.                                                          |
| --onnxplugin     | Optional     | Compiles the liboponnx_plugin_nn.so library.                                                        |
| --opgraph        | Optional     | Compiles the libopgraph_nn.so library. Cannot be used together with --pkg; cannot be used together with --ops unless -u is specified.                                      |
| --ophost         | Optional     | Compiles the libophost_nn.so library. Cannot be used together with --pkg; cannot be used together with --ops unless -u is specified.                                       |
| --opapi          | Optional     | Compiles the libopapi_nn.so library. Cannot be used together with --pkg; cannot be used together with --ops unless -u is specified.                                        |
| --run_example    | Optional     | Compiles the samples of the specified operators and modes and runs the compiled executable files. Use --run_example --help to view the usage.     |
| --example_name   | Optional     | Used with --run_example to specify the name of the sample to be run.                                             |
| --genop          | Optional     | Creates the initial directory of an AI Core custom operator. The format is --genop=op_class/op_name.                         |
| --genop_aicpu    | Optional     | Creates the initial directory of an AI CPU custom operator. The format is --genop_aicpu=op_class/op_name.                    |
| --opkernel_aicpu | Optional     | Compiles the AICPU binary kernel.                                                          |
| --opkernel_aicpu_test | Optional | Compiles and runs the AICPU operator kernel unit tests.                                                        |
| --no_force       | Optional     | Does not force compilation of the kernels of dependent operators. Only compiles the specified operators.                                                          |
| --torch_extension | Optional    | Only compiles the whl installation package of torch_extension. Supports specifying a single operator for packaging with --ops.                           |
| --experimental   | Optional     | Compiles the user operators under the experimental directory.                                                           |
| --mssanitizer    | Optional     | Enables the kernel-side mssanitizer memory detection function. Cannot be used together with --oom or --bisheng_flags.              |
| --oom            | Optional     | Enables kernel-side oom memory detection.                                                   |
| --dump_cce       | Optional     | Enables the kernel-side dump precompiled file function.                                                      |
| --cann_3rd_lib_path| Optional   | The directory where third-party libraries are stored in offline compilation scenarios. The default value is ./third_party.                                   |
| --simulator      | Optional     | Used with --run_example to enable simulator mode to run the --run_example task. In simulation mode, the corresponding simulation library is linked based on soc_version.          |
| --bisheng_flags  | Optional     | Specifies the Bisheng compiler compilation parameters. Multiple compilation parameters are separated by commas ",". Cannot be used together with --mssanitizer, --oom, or --dump_cce.     |
| --kernel_template_input    | Optional     | Specifies the tilingKey template used when compiling the kernel. Only one template can be specified. Used with --ops and only one operator can be specified. The binary files of other operators that this operator depends on are not compiled.     |
