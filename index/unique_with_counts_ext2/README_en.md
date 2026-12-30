# UniqueWithCountsExt2

English | [简体中文](./README.md)

## Function

Sort slices along the specified axis in lexicographic order and remove duplicates. The AICPU kernel returns the unique slices, their first positions in the input, their counts and optional inverse indices.

For example, given `[3, 1, 3, 2]` on axis 0 with inverse indices enabled, the four outputs are `[1, 2, 3]`, `[1, 3, 0]`, `[1, 1, 2]` and `[2, 0, 2, 1]`.

## Constraints

The input must have at least one dimension. The `aclnnUniqueDim` API allows only the selected dimension to have size zero. Existing GE graphs retain the original empty-slice behavior. If the selected axis is nonempty and another dimension is zero, the kernel returns zero groups for axis 0 and one group for any other axis. The axis tensor holds one INT32 or INT64 value in `[-rank(x), rank(x))`. The compatibility attribute `sorted` does not change the ordering. The index and count type defaults to INT64 and can be set to INT32 with `out_idx`. When `return_inverse` is false, the inverse output has length zero.

## Invocation

- The [aclnnUniqueDim API](docs/aclnnUniqueDim_en.md) returns values, inverse indices and counts. See the [eager example](examples/test_aclnn_unique_dim.cpp).
