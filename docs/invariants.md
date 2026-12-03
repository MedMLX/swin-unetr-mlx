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

Run `z3 tests/proofs/geometry.smt2` to refute the seven violations above and
`python -m pytest tests/test_geometry_properties.py tests/test_medmlx.py` to
exercise array layouts, exact labels, affines, and the pinned MONAI fixtures.
The solver models exact integer or real arithmetic and compares scores after
rounding. The tests exercise the floating-point implementation.
