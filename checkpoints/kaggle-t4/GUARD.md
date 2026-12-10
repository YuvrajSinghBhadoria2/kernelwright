# The guard, proven on a kernel that writes nothing

## guard: rmsnorm

A kernel that allocates its output and writes nothing, run through the same trial code twice.

| arm | correctness | verdict |
|---|---|---|
| guarded | 0/4 shapes | rejected: non-finite output |
| unguarded | 0/4 shapes | rejected: Mismatched elements: 64396 / 65536 (98.3%) \| Greatest absolute difference: 10.53369140625 at index (2, 760) (up to 0.02  |

The guarded arm is the claim: an empty kernel is rejected because the output it never wrote is NaN, not because the allocator happened to recycle the wrong block. The unguarded arm is what the old harness did on this machine, recorded as measured.


## guard: silu_mul

A kernel that allocates its output and writes nothing, run through the same trial code twice.

| arm | correctness | verdict |
|---|---|---|
| guarded | 0/3 shapes | rejected: non-finite output |
| unguarded | 0/3 shapes | rejected: non-finite output |

The guarded arm is the claim: an empty kernel is rejected because the output it never wrote is NaN, not because the allocator happened to recycle the wrong block. The unguarded arm is what the old harness did on this machine, recorded as measured.


## guard: softmax_rows

A kernel that allocates its output and writes nothing, run through the same trial code twice.

| arm | correctness | verdict |
|---|---|---|
| guarded | 0/3 shapes | rejected: non-finite output |
| unguarded | 1/3 shapes | rejected: non-finite output |

The guarded arm is the claim: an empty kernel is rejected because the output it never wrote is NaN, not because the allocator happened to recycle the wrong block. The unguarded arm is what the old harness did on this machine, recorded as measured.
