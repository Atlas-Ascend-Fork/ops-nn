# EinsumPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:12:20.855Z pushedAt=2026-11-25T07:56:35.436Z nl=2 -->

## Fusion Pattern

This fusion rule constructs the corresponding computation graph based on the expression of the Einsum operator. In the following figures, the dashed nodes are operators that may be added depending on the actual expression.

- **Static shape use cases** include the following two cases:

  Static shape, single-input case:

  ![EinsumPass_1](../../../docs/en/figures/EinsumPass_1.png)

  Fused into

  ![EinsumPass_2](../../../docs/en/figures/EinsumPass_2.png)

  Static shape, dual-input case (depending on the specific expression, the two inputs of the MatMul-type operator may be swapped):

  ![EinsumPass_3](../../../docs/en/figures/EinsumPass_3.png)

  Fused into

  ![EinsumPass_4](../../../docs/en/figures/EinsumPass_4.png)

- In **dynamic shape use cases**, before fusion the graph to which the Einsum operator belongs is always a dual-input case, as shown in the following figure:

  ![EinsumPass_5](../../../docs/en/figures/EinsumPass_5.png)

  Dynamic shape use cases currently support 28 expressions. The graphs after fusion are as follows:

 1. Einsum expression of the form "abc,cde-\>abde":

    ![EinsumPass_6](../../../docs/en/figures/EinsumPass_6.png)

 2. Einsum expression of the form "abcd,aecd-\>aceb" (the two inputs of the BatchMatMul operator are swapped):

    ![EinsumPass_7](../../../docs/en/figures/EinsumPass_7.png)

 3. Einsum expression of the form "abcd,adbe-\>acbe":

    ![EinsumPass_8](../../../docs/en/figures/EinsumPass_8.png)

 4. Einsum expression of the form "abcd,cde-\>abe":

    ![EinsumPass_9](../../../docs/en/figures/EinsumPass_9.png)

 5. Einsum expression of the form "abc,cd-\>abd":

    ![EinsumPass_10](../../../docs/en/figures/EinsumPass_10.png)

 6. Einsum expression of the form "abc,dc-\>abd":

    ![EinsumPass_11](../../../docs/en/figures/EinsumPass_11.png)

 7. Einsum expression of the form "abc,abd-\>dc" (the two inputs of the MatMulV2 operator are swapped):

    ![EinsumPass_12](../../../docs/en/figures/EinsumPass_12.png)

 8. Einsum expression of the form "abc,dec-\>abde":

    ![EinsumPass_13](../../../docs/en/figures/EinsumPass_13.png)

 9. Einsum expression of the form "abc,abde-\>dec":

    When TensorB has a static shape: ![EinsumPass_14](../../../docs/en/figures/EinsumPass_14.png)

    When TensorB has a dynamic shape:

    ![EinsumPass_15](../../../docs/en/figures/EinsumPass_15.png)

10. Einsum expression of the form "abcd,aecd-\>acbe":

    ![EinsumPass_16](../../../docs/en/figures/EinsumPass_16.png)

11. Einsum expression of the form "abcd,acbe-\>aecd":

    ![EinsumPass_17](../../../docs/en/figures/EinsumPass_17.png)

12. Einsum expression of the form "abcd,ecd-\>abe":

    ![EinsumPass_18](../../../docs/en/figures/EinsumPass_18.png)

13. Einsum expression of the form "abcd,abe-\>ecd":

    When TensorA has a static shape:

    ![EinsumPass_19](../../../docs/en/figures/EinsumPass_19.png)

    When TensorA has a dynamic shape:

    ![EinsumPass_20](../../../docs/en/figures/EinsumPass_20.png)

14. Einsum expression of the form "abcd,acbe-\>adbe":

    ![EinsumPass_21](../../../docs/en/figures/EinsumPass_21.png)

    Depending on whether the input shape is dynamic, the **Reshape dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_22](../../../docs/en/figures/EinsumPass_22.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_23](../../../docs/en/figures/EinsumPass_23.png)

15. Einsum expression of the form "abcd, abde-\>abce":

    ![EinsumPass_24](../../../docs/en/figures/EinsumPass_24.png)

16. Einsum expression of the form "abcd, abce-\>abde":

    ![EinsumPass_25](../../../docs/en/figures/EinsumPass_25.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_26](../../../docs/en/figures/EinsumPass_26.png)

17. Einsum expression of the form "abcd, aebd-\>aebc":

    ![EinsumPass_27](../../../docs/en/figures/EinsumPass_27.png)

    Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

    ![EinsumPass_28](../../../docs/en/figures/EinsumPass_28.png)

18. Einsum expression of the form "abcd, abce-\>acde":

    ![EinsumPass_29](../../../docs/en/figures/EinsumPass_29.png)

    Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

    ![EinsumPass_30](../../../docs/en/figures/EinsumPass_30.png)

19. Einsum expression of the form "abc, abd-\>acd":

    ![EinsumPass_31](../../../docs/en/figures/EinsumPass_31.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_32](../../../docs/en/figures/EinsumPass_32.png)

20. Einsum expression of the form "ab, cb-\>ac":

    ![EinsumPass_33](../../../docs/en/figures/EinsumPass_33.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_34](../../../docs/en/figures/EinsumPass_34.png)

21. Einsum expression of the form "abc, acd-\>abd":

    ![EinsumPass_35](../../../docs/en/figures/EinsumPass_35.png)

22. Einsum expression of the form "abc, adc-\>abd":

    ![EinsumPass_36](../../../docs/en/figures/EinsumPass_36.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_37](../../../docs/en/figures/EinsumPass_37.png)

23. Einsum expression of the form "abcd, ced-\>abce":

    ![EinsumPass_38](../../../docs/en/figures/EinsumPass_38.png)

    Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

    ![EinsumPass_39](../../../docs/en/figures/EinsumPass_39.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_40](../../../docs/en/figures/EinsumPass_40.png)

24. Einsum expression of the form "abcd, ebcd-\>bcae":

    ![EinsumPass_41](../../../docs/en/figures/EinsumPass_41.png)

    Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

    ![EinsumPass_42](../../../docs/en/figures/EinsumPass_42.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_43](../../../docs/en/figures/EinsumPass_43.png)

25. Einsum expression of the form "abcd, dabe-\>cabe":

    ![EinsumPass_44](../../../docs/en/figures/EinsumPass_44.png)

    Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

    ![EinsumPass_45](../../../docs/en/figures/EinsumPass_45.png)

26. Einsum expression of the form "a, b-\>ab":

    ![EinsumPass_46](../../../docs/en/figures/EinsumPass_46.png)

27. Einsum expression of the form "abcd, aecd-\>eb":

    ![EinsumPass_47](../../../docs/en/figures/EinsumPass_47.png)

    Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

    ![EinsumPass_48](../../../docs/en/figures/EinsumPass_48.png)

    Depending on whether the input shape is dynamic, the **Transpose dym/stc** node in the figure above contains the following operators:

    ![EinsumPass_49](../../../docs/en/figures/EinsumPass_49.png)

28. Einsum expression of the form "abcd, eb-\>aecd":

  ![EinsumPass_50](../../../docs/en/figures/EinsumPass_50.png)

  Depending on whether the input shape is dynamic, the **Reshape** node in the figure above contains the following operators:

  ![EinsumPass_51](../../../docs/en/figures/EinsumPass_51.png)

1. Other dynamic shape use cases include the following two cases:
    1. Single-input case:

        ![EinsumPass_52](../../../docs/en/figures/EinsumPass_52.png)

        After fusion

        ![EinsumPass_53](../../../docs/en/figures/EinsumPass_53.png)

    2. Dual-input case:
        1. Use case 1

            ![EinsumPass_54](../../../docs/en/figures/EinsumPass_54.png)

            After fusion

            ![EinsumPass_55](../../../docs/en/figures/EinsumPass_55.png)

            Unsqueeze, ReduceSum, and Squeeze are all optional, and each can appear multiple times.

        2. Use case 2

            ![EinsumPass_56](../../../docs/en/figures/EinsumPass_56.png)

            After fusion

            ![EinsumPass_57](../../../docs/en/figures/EinsumPass_57.png)

            Unsqueeze, ReduceSum, Unsqueeze/FlattenV2, Reshape, Transpose, and Squeeze are all optional. ReduceSum and Unsqueeze/FlattenV2 can appear multiple times.

## Constraints

- This fusion rule is enabled by default and cannot be disabled.
- The Einsum operator can have only 1 or 2 inputs, and the number of elements in the input tensors must not overflow the int64 range.
- In static shape use cases, only Einsum expressions of the single-input single-output or dual-input single-output form are supported.
- In static shape use cases, repeated dimension labels in the input or output expressions are not supported.
- In static shape use cases, when the operator after fusion is BatchMatMul, the input tensor data types support only float16 and float32.
- In dynamic shape use cases, except for the general decomposition use case, only the following Einsum expression forms are supported (the specific dimension labels are examples only), 28 in total: "abc,cde-\>abde", "abcd,aecd-\>aceb", "abcd,adbe-\>acbe", "abcd,cde-\>abe", "abc,cd-\>abd", "abc,dc-\>abd", "abc,abd-\>dc", "abc,dec-\>abde", "abc,abde-\>dec", "abcd,aecd-\>acbe", "abcd,acbe-\>aecd", "abcd,ecd-\>abe", "abcd,abe-\>ecd", "abcd,acbe-\>adbe", "abc,acd-\>abd", "abc,adc-\>abd", "abc,abd-\>acd", "ab,cb-\>ac", "a,b-\>ab", "abcd,abde-\>abce", "abcd,abce-\>abde", "abcd,abce-\>acde", "abcd,aebd-\>aebc", "abcd,ced-\>abce", "abcd,aecd-\>eb", "abcd,eb-\>aecd", "abcd,ebcd-\>bcae", "abcd,dabe-\>cabe".
- In dynamic shape cases, the number of input dimensions must match the number of dimensions in the corresponding Einsum input expression.
- In dynamic shape use cases, Einsum expressions of single-input single-output, dual-input single-output, or empty output are supported. Repeated dimension labels in the input or output expressions are not supported. The output dimension labels must appear in the input.
- In dynamic shape use cases, only input tensors with up to four dimensions are supported.

## Applicable Products

<!-- npu="910b" id1 -->
Atlas A2 products
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 products
<!-- end id2 -->

<!-- npu="960" id3 -->
Ascend 960DT products
<!-- end id3 -->
<!-- npu="950" id4 -->
Ascend 950PR&950DT products
<!-- end id4 -->
