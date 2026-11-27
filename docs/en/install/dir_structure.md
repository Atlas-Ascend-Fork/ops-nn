# Project Directory

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-17T11:51:24.056Z pushedAt=2026-11-18T02:41:59.420Z nl=2 -->

> Some directories listed in this chapter are optional. Refer to the actual deliverables. In particular, the **single-operator directory** differs across use cases. Details are as follows:
>
> - If the op_host directory is missing, the operator may call the op_host implementation of another operator. Refer to the source code in the op_api or op_graph directory of this operator for the call logic. Alternatively, the Kernel may not have an Ascend C implementation yet. If needed, developers are welcome to contribute the operator by referring to the [Contribution Guide](../../../CONTRIBUTING.md).
> - If the op_kernel directory is missing, the operator may call the op_kernel implementation of another operator. Refer to the source code in the op_api or op_graph directory of this operator for the call logic. Alternatively, the Kernel may not have an Ascend C implementation yet. If needed, developers are welcome to contribute the operator by referring to the [Contribution Guide](../../../CONTRIBUTING.md).
> - If the op_api directory is missing, the operator does not support aclnn calls yet.
> - If the op_graph directory is missing, the operator does not support graph mode calls yet.

The full project directory hierarchy is described as follows:

```text
├── cmake                                               # Project build directory
│   ├── aclnn_ops_nn.h.in                               # aclnn aggregate header template
│   └── ...
├── common                                              # Project common header files and common code
│   ├── CMakeLists.txt
│   ├── inc                                             # Common header file directory
│   └── src                                             # Common code directory
├── ${op_class}                                         # Operator category, such as activation, conv, and matmul operators
│   ├── ${op_name}                                      # Operator project directory. ${op_name} indicates the operator name in lowercase underscore form.
│   │   ├── CMakeLists.txt                              # Operator CMakeList entry
│   │   ├── README.md                                   # Operator introduction document
│   │   ├── docs                                        # Operator document directory
│   │   │   └── aclnn${OpName}.md                       # Operator aclnn API introduction document. ${OpName} indicates the operator name in upper camel case form.
│   │   ├── examples                                    # Operator call example directory
│   │   │   ├── test_aclnn_${op_name}.cpp               # Example of calling the operator through aclnn
│   │   │   └── test_geir_${op_name}.cpp                # Example of calling the operator through geir
│   │   ├── op_graph                                    # Graph fusion related implementation
│   │   │   ├── CMakeLists.txt                          # CMakeList file on the op_graph side
│   │   │   ├── ${op_name}_graph_infer.cpp              # InferDataType file that implements operator data type deduction
│   │   │   ├── ${op_name}_proto.h                      # Operator prototype definition, used to identify operators in graph optimization and fusion phases
│   │   │   └── fusion_pass                             # Operator fusion rule directory
│   │   ├── op_host                                     # Host-side implementation
│   │   │   ├── config                                  # Optional. Binary configuration file. If not configured, the project generates it automatically.
│   │   │   │   ├── ${soc_version}                      # Binary information configured for the operator on the NPU. ${soc_version} indicates the NPU model.
│   │   │   │   │   ├── ${op_name}_binary.json          # Operator binary configuration file
│   │   │   │   │   └── ${op_name}_simplified_key.ini   # Operator SimplifiedKey configuration information
│   │   │   │   └── ...
│   │   │   ├── ${op_name}_def.cpp                      # Operator information library that defines basic operator information, such as name, inputs and outputs, and data types
│   │   │   ├── ${op_name}_infershape.cpp               # Optional. InferShape implementation that deduces the output shape based on the operator shape. If not configured, the output shape is the same as the input shape.
│   │   │   ├── ${op_name}_tiling_${sub_case}.cpp       # Optional. Tiling optimization for certain sub-cases. ${sub_case} indicates the sub-case. For example, ${op_name}_tiling_arch35 is the optimization for the arch35 architecture. If this file is absent, the operator has no specific Tiling strategy for the corresponding sub-case. Note: The Tiling implementation file name must contain the `_tiling` identifier to be recognized and compiled by the build system.
│   │   │   ├── ${op_name}_tiling_${sub_case}.h         # Optional. Header file used by the Tiling implementation in the ${sub_case} sub-case
│   │   │   ├── ${op_name}_tiling.cpp                   # Optional. If this file is absent, there is no Tiling implementation in the corresponding use case (dividing tensors into multiple small blocks and distinguishing data types for parallel computation).
│   │   │   ├── ${op_name}_tiling.h                     # Optional. Header file used by the Tiling implementation
│   │   │   └── CMakeLists.txt                          # CMakeList file on the Host side
│   │   ├── op_api                                      # Optional. Directory of operator aclnn implementation files. If not configured, the project generates it automatically.
│   │   │   ├── aclnn_${op_name}.cpp                    # Operator aclnn API implementation file
│   │   │   ├── aclnn_${op_name}.h                      # Operator aclnn API implementation header file
│   │   │   ├── ${op_name}.cpp                          # Operator l0 API implementation file
│   │   │   ├── ${op_name}.h                            # Operator l0 API implementation header file
│   │   │   └── CMakeLists.txt
│   │   ├── op_kernel                                   # Device-side Kernel implementation of the AI Core operator
│   │   │   ├── ${sub_case}                             # Optional. Directory used by the ${sub_case} sub-case
│   │   │   │   ├── ${op_name}_${model}.h               # Operator kernel implementation file. ${model} indicates the user-defined file name suffix, usually the Tiling template name.
│   │   │   │   └── ...
│   │   │   ├── ${op_name}_tiling_key.h                 # Optional. TilingKey file that defines the Key of the Tiling strategy and identifies different division methods. If not configured, the operator has no corresponding Tiling strategy.
│   │   │   ├── ${op_name}_tiling_data.h                # Optional. TilingData file that stores Tiling strategy related configuration information, such as block size and parallelism. If not configured, the operator has no corresponding Tiling strategy.
│   │   │   ├── ${op_name}.cpp                          # Kernel entry file that contains the main function and scheduling logic
│   │   │   └── ${op_name}.h                            # Kernel implementation file that defines the Kernel header file, including function declarations, structure definitions, and logic implementation
│   │   ├── op_kernel_aicpu                             # Optional. Device-side Kernel implementation of the AI CPU operator
│   │   │   ├── ${op_name}_aicpu.cpp                    # Kernel entry file that contains the main function and scheduling logic
│   │   │   └── ${op_name}_aicpu.h                      # Kernel header file that contains function declarations, structure definitions, and logic implementation
│   │   └── tests                                       # Operator test case directory
│   │       ├── CMakeLists.txt
│   │       └── ut                                      # Optional. UT test cases. Develop corresponding cases based on actual conditions.
│   │           ├── CMakeLists.txt                      # CMakeList file for UT cases
│   │           ├── graph_plugin                        # graph_plugin test case directory
│   │           │   ├── CMakeLists.txt
│   │           │   └── fusion_pass                     # Fusion rule test case directory
│   │           │       └── CMakeLists.txt
│   │           ├── op_host                             # op_host test case directory
│   │           │   ├── CMakeLists.txt
│   │           │   ├── ${op_name}_regbase_tiling.h
│   │           │   ├── op_api                          # op_api test case directory
│   │           │   │   ├── CMakeLists.txt
│   │           │   │   └── test_aclnn_${op_name}.cpp   # Operator aclnn test case file
│   │           │   ├── test_${op_name}_${sub_case}.cpp # op_host test case file in the ${sub_case} sub-case
│   │           │   ├── test_${op_name}.cpp             # op_host test case file
│   │           │   ├── test_${op_name}_infershape.cpp  # Operator InferShape test case file
│   │           │   └── test_${op_name}_tiling.cpp      # Operator Tiling test case file
│   │           └── op_kernel                           # op_kernel test case directory
│   │               ├── CMakeLists.txt
│   │               │── test_${op_name}.cpp             # Operator Kernel test case file
│   │               └── ${op_name}_data                 # Optional. Data comparison and generation scripts that the op_kernel test cases depend on. If not configured, implement them manually in the corresponding cases.
│   │                   ├── compare_data.py             # Data script
│   │                   └── gen_data.py                 # Data generation script
│   └── ...
├── docs                                                # Project related document directory
├── examples                                            # End-to-end operator development and call examples
│   ├── add_example                                     # AI Core operator example directory
│   │   ├── CMakeLists.txt                              # Operator build configuration file
│   │   ├── examples                                    # Operator usage example directory
│   │   ├── op_graph                                    # Operator graph construction related directory
│   │   ├── op_host                                     # Directory of operator information library, Tiling, and InferShape related implementations
│   │   ├── op_kernel                                   # Operator Kernel directory
│   │   └── tests                                       # Operator test case directory
│   ├── add_example_aicpu                               # AI CPU operator example directory
│   │   ├── CMakeLists.txt                              # Operator build configuration file
│   │   ├── examples                                    # Operator usage example directory
│   │   ├── op_graph                                    # Operator graph construction related directory
│   │   ├── op_host                                     # Operator information library and InferShape related implementations
│   │   ├── op_kernel_aicpu                             # Operator Kernel directory
│   │   └── tests                                       # Operator test case directory
│   ├── fast_kernel_launch_example                      # Lightweight, high-performance operator development project template
│   │   ├── ascend_ops                                  # Example operator implementation directory
│   │   ├── CMakeLists.txt                              # Operator build configuration file
│   │   ├── README.md                                   # Description of the lightweight, high-performance operator development project
│   │   ├── requirements.txt
│   │   └── setup.py                                    # Build script
│   ├── CMakeLists.txt
│   └── README.md                                       # Project example introduction document
├── experimental                                        # Directory for user-defined operators
├── scripts                                             # Script directory that contains configuration files related to custom operators and Kernel builds
├── tests                                               # Project-level test directory
│   ├── requirements.txt                                # Third-party components that the test cases depend on
│   └── ut                                              # UT case project
│       ├── CMakeLists.txt                              # CMakeList script of the UT project
│       ├── common                                      # Common code used in the UT project
│       ├── op_api                                      # op_api test project
│       ├── op_host                                     # op_host test project
│       └── op_kernel                                   # op_kernel test project
├── CMakeLists.txt                                      # Project CMakeList entry
├── CONTRIBUTING.md                                     # Project contribution guide file
├── LICENSE                                             # Project open source license information
├── OAT.xml                                             # Configuration script used by repository tools to check whether the License is compliant
├── README.md                                           # Overall project introduction document
├── SECURITY.md                                         # Project security statement file
├── build.sh                                            # Project build script
├── install_deps.sh                                     # Project dependency package installation script
├── requirements.txt                                    # Third-party dependency packages of the project
└── version.info                                        # Project version information
```
