# Geometry invariants

## Source grid

Let the source affine `A` map voxel centers to RAS millimeters. A reorientation
defines `i = Pj + t`, where `P` permutes and flips spatial axes, and a flipped axis
of length `n` has offset `n - 1`. The inverse permutation restores the axis order.
Each flip maps `[0, n)` to itself and is its own inverse. The reoriented affine
`A [P | t]` therefore maps `j` to the same physical point as `A` maps `i`.

MedMLX Core plans the spacing grid using the same three-dimensional MONAI
zoom, corner extent, and offset calculation. For a destination affine `B`,
resampling uses `solve(A, B)` to map destination indices into the source.
With half-pixel normalization, a center `i` maps to `2(i + 0.5) / n - 1`.
The inverse gives `i` in real arithmetic. After border clipping, the lower
trilinear index is within bounds. An upper corner beyond the last voxel has
zero weight on that axis.

The inverse record stores the pre-spacing affine and shape. The final NIfTI
uses the admitted ITK affine and source dimensions. Floating-point affine
products can round, and MONAI can return the starting affine on a same-size
grid within its affine tolerance. NIfTI stores the written form at header
precision.

## Crops and labels

The cropped-logit index `j` selects padded index `start + j`. It stays inside
the padded grid for `0 <= j < length` and `start + length <= padded length`.
A depth gather restricted to planes `[lo, hi]` uses `index - lo` to select the
same voxel from that range, including when the source is a strided view.

Each interpolation chunk rounds its scores to float32 before taking argmax.
Keeping the earlier channel on a tie yields the first maximum. Spatial
permutation and flips move all channels at each voxel together, so argmax
can precede inverse reorientation. The shared trilinear sampler can round
scores differently. The regression for the cropped `2 × 7 × 1` grid records
label 1 at index `(1, 3, 0)` with the bundle arithmetic. The shared sampler
ties there at float32 and selects label 0.

## Swin network indexing

For an arbitrary spatial extent `v >= 1`, `block()` sets window size
`w = min(7, v)` and padding `p = (w - v % w) % w`, so the padded extent
`P = v + p` is a positive multiple of `w`. `partition()` and `reverse()`
factor `P` into `n_win * w` windows via `(win, loc) <-> win * w + loc`, and
the unpadding slice `[:v]` stays inside `[0, P)` and preserves every input
voxel.

When an axis is shifted (`v > 7`, `w = 7`, `s = 3`, `n_win >= 2`), `mask()`
partitions `[0, P)` into `[0, P - w)`, `[P - w, P - s)`, and `[P - s, P)`.
Under cyclic shift `-s`, tokens in the same window share a region index if and
only if both or neither wrapped around the boundary, and the resulting additive
mask (`0.0` vs `-100.0`) is symmetric and zero on the diagonal.

In `merge()`, odd-side padding `p = v % 2` gives an even extent `P = v + p`,
and the 2x strided phases `(idx, phase) <-> 2 * idx + phase` form a bijection
onto `[0, P)`. Under `monai-1.6`, the eight `(i, j, k)` phases injectively cover
all eight sub-voxel positions of each `2x2x2` cell (`monai-1.4` retains the
legacy repeated phases).

For same-padded `3x3x3` convolutions falling back to `mx.conv3d` with depth
`D > 12`, `conv()` processes 12-plane output slabs `[start, stop)` from input
slice `[max(start - 1, 0), min(stop + 1, D))` with left/right boundary halo
flags `start == 0` and `stop == D`. The padded slab has length
`(stop - start) + 2`, and every kernel tap `kd in {0, 1, 2}` hits zero padding
when out of bounds and exact source plane `start + dz + kd - 1` otherwise.

Run `z3 tests/proofs/geometry.smt2` and `z3 tests/proofs/swin_network.smt2`
(or `python -m pytest tests/proofs/test_proofs.py`) to refute the geometry and
Swin network violations, and `python -m pytest tests/test_geometry_properties.py tests/test_medmlx.py tests/test_network_properties.py`
to exercise array layouts, exact labels, affines, network equivalence, and the
pinned MONAI fixtures. The solver models exact integer or real arithmetic and
compares scores after rounding. The tests exercise the floating-point
implementation.
