# Technical notes

These notes cover what each speed and memory change does in the SwinUNETR
runner, how much it saves and what stays bit-identical. The
[README](../README.md) covers usage. Every change below leaves the stitched
logits and the written masks unchanged unless a section says otherwise.

## Summary

| Change | Effect | Output change |
| :--- | :--- | :--- |
| [Column-gather resampler](#column-gather-resampler) | Postprocessing and writing 2.432 → 1.994 s (HCC_001) and 3.106 → 1.810 s (HCC_063) on the M1 Max | Bit-identical |
| [Staged network evaluation](#staged-network-evaluation) | Peak MLX 8.24 → 6.35 GB on a 768×768×101 CT (M5 Max); runner call 23.7 → 24.8 s | Byte-identical masks |
| [Plane-range gather](#restoring-from-cropped-window-logits) | HCC_001 postprocessing and writing 2.001 → 0.928 s, footprint 21.36 → 18.75 GiB (M1 Max) | Byte-identical masks |
| [MLX cache cap](#paired-cap-sweep) | In the sweep, footprint fell 44.2% to 69.0% and full run time rose by 16.59% to 43.27% | Byte-identical masks |

## Measurement setup

| Measurements | Mac | macOS | MLX | medmlx-core | NumPy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Resampler, plane-range gather, cache | M1 Max, 64 GiB | 27.2.1 | 0.32.4 | 0.3.0 | 2.5.4 |
| Staged network evaluation | M5 Max | — | 0.32.5 | — | — |
| Metal inference profile | M5 Max, 128 GiB | 27.2.1 | 0.32.5 (Python 3.13.17) | 0.3.2 | 2.5.4 |

- **Checkpoint:** the released SwinUNETR BTCV checkpoint from
  `MedMLX/swin-unetr-mlx` at revision
  `0052abb4bfb1c56bd7d52d5353267393399b8743`.
- **Inference:** four 96×96×96 windows per batch, 50% overlap and resident
  stitching.
- **Pairs:** values are medians of six alternating fresh-process pairs per CT
  after one uncounted round. The baseline is `548efc0` unless noted.
- **Timing:** full-process time includes startup, CT and local checkpoint
  loading, inference and the mask write.
- **Memory:** MLX peak is the runner's allocator high-water mark during
  inference. Process footprint is the macOS high-water mark over the full
  process.
- **CTs:** HCC_001 (512×512×36) and HCC_063 (512×512×99) from HCC-TACE-Seg.

## Column-gather resampler

The axis-aligned resampler gathers x columns once per z slab and reuses a
float64 buffer for the weighted corner products. This preserves the trilinear
corner order and applies during preprocessing and mask restoration. It cuts
postprocessing and writing time by 41% to 42% on HCC_063 and 16% to 21% on
HCC_001 (paired intervals below). Each cell is before → after.

| HCC-TACE-Seg CT | Input shape | Full process (s) | Inference (s) | Postprocessing and writing (s) | Peak MLX (GiB) | Peak process footprint (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HCC_001 | 512×512×36 | 14.790 → 14.325 | 11.825 → 11.806 | 2.432 → 1.994 | 6.46 → 6.46 | 21.68 → 21.36 |
| HCC_063 | 512×512×99 | 37.715 → 36.605 | 33.847 → 34.010 | 3.106 → 1.810 | 6.46 → 6.46 | 16.57 → 16.66 |

The 96.9% paired intervals for the postprocessing and writing time were −21.0%
to −16.3% on HCC_001 and −42.3% to −40.7% on HCC_063. Full-process intervals
were −4.12% to −1.23% and −4.34% to −2.03%, respectively. The HCC_001
full-process interval overlaps the 2% noise band. On both CTs, the stitched
float32 logits before softmax and the complete written NIfTI files matched the
baseline bit for bit.

## Staged network evaluation

Evaluating the network in stages lowers peak MLX allocation by about 1.9 GB
without changing any output. The network evaluates each Swin level, encoder and
decoder stage before building the next, releases the upsampled features and skip
once they are concatenated, and evaluates each convolution of a full-resolution
residual block separately. The operations are unchanged.

Measured on an M5 Max with MLX 0.32.5, four windows per batch:

- **768×768×101 abdominal CT:** peak MLX allocation fell from **8.24 to
  6.35 GB**. The full runner call took 23.7 s before and 24.8 s after.
- **HCC_063 (512×512×99):** the peak fell from 7.95 to 6.06 GB.
- **Masks:** byte-identical on both scans.

For one batch of four windows from HCC_063, the logits matched bit for bit in
every precision mode. Each batch time is the best of three calls in one process,
and each peak is the MLX allocator peak after a reset before the call.

| Precision | Peak MLX before → after (GB) | Batch time before → after (ms) |
| --- | ---: | ---: |
| `source-fp32` | 7.510 → 5.620 | 606 → 620 |
| `tf32` | 8.443 → 6.312 | 620 → 640 |
| `fast-fp16` | 7.613 → 5.157 | 372 → 377 |

## Restoring from cropped window logits

A CT whose resampled grid is shorter than the 96-voxel window on one axis is
padded for inference, and its stitched logits come back as a cropped view of the
padded array. `ndarray.take` makes a non-contiguous source C-contiguous before it
gathers ([NumPy 2.5.4 take implementation](https://github.com/numpy/numpy/blob/v2.5.4/numpy/_core/src/multiarray/item_selection.c#L223-L237)),
so each restoration chunk copied the whole 14-channel volume to read a few
planes. For a non-contiguous source the resampler now gathers each chunk's depth
planes from that chunk's own range of planes. Contiguous logits take the same
path as before.

Comparison of the column-gather implementation with and without the plane-range
gather, on the M1 Max setup above:

| HCC-TACE-Seg CT | Resampled grid | Full process (s) | Postprocessing and writing (s) | Peak MLX (GiB) | Peak process footprint (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| HCC_001 | 267×267×88, padded to 96 | 14.470 → 13.355 | 2.001 → 0.928 | 6.46 → 6.46 | 21.36 → 18.75 |
| HCC_063 | 294×294×124 | 37.000 → 37.075 | 1.843 → 1.818 | 6.46 → 6.46 | 16.64 → 16.64 |

- **HCC_001** (non-contiguous logits): 96.9% paired intervals of −8.8% to
  −4.7% for full-process time, −54.6% to −52.8% for postprocessing and writing,
  and −12.3% to −12.2% for peak process footprint.
- **HCC_063** (contiguous logits): full-process interval −2.1% to +2.2% and
  footprint interval −0.3% to +0.1%.
- **Masks:** on each CT, all seven masks written with the plane-range gather,
  including the warm-up, matched the baseline files byte for byte.

## MLX buffer cache

By default, `medmlx-core` limits MLX's free buffer cache to 512 MiB, 1 GiB or
2 GiB based on system memory. Set `MEDMLX_MLX_CACHE_LIMIT_MB` to a size in MiB
to override that limit or to `off` to leave the MLX setting unchanged.

### Uncapped memory attribution

The diagnostic ran each CT once through the column-gather implementation,
before the plane-range gather was added. It sampled MLX's current active and
cached bytes, its allocator high-water mark and the macOS physical footprint
about every 10 ms. Values are GiB. The footprint column is a current reading at
the named boundary or peak sample. The MLX peak counter starts over at
inference.

| CT | Stage | MLX active | MLX cache | MLX peak | Process footprint |
| --- | --- | ---: | ---: | ---: | ---: |
| HCC_001 | After CT and weights load | 0.24 | 0.24 | 0.47 | 0.73 |
| HCC_001 | After inference | 0.42 | 16.49 | 6.46 | 18.28 |
| HCC_001 | At restoration peak | 0.42 | 16.49 | 6.46 | 20.96 |
| HCC_001 | After postprocessing | 0.42 | 16.49 | 6.46 | 17.86 |
| HCC_063 | After CT and weights load | 0.24 | 0.24 | 0.47 | 0.82 |
| HCC_063 | After inference | 0.42 | 14.51 | 6.46 | 16.50 |
| HCC_063 | At restoration peak | 0.42 | 14.51 | 6.46 | 16.65 |
| HCC_063 | After postprocessing | 0.42 | 14.51 | 6.46 | 16.60 |

- **Cache share:** at the process peaks, the cache counter was 79% and 87% of
  the footprint. Subtracting the contemporaneous MLX active and cache counters
  leaves about 4.05 GiB on HCC_001 and 1.73 GiB on HCC_063 for host arrays and
  other runtime memory. This is an estimate because the allocator and macOS
  track memory at different boundaries.
- **Batch shapes:** HCC_001's resampled grid is 267×267×88, padded to
  267×267×96. Its 25 windows leave a final single-window batch after six batches
  of four, and the cache grows from 14.33 GiB after the last full batch to
  16.49 GiB after that shorter batch. HCC_063 resamples to 294×294×124 and runs
  72 windows in 18 full batches, reusing the same batch shapes.
- **Inputs and outputs:** the FP32 source CTs occupy 36 and 99 MiB, and the
  preprocessed inputs 24 and 41 MiB. Resident stitching holds a 366 or 572 MiB
  logits array, plus a 26 or 41 MiB count map during inference. Softmax reuses
  the logits allocation. The restored float32 masks occupy 36 and 99 MiB. The
  per-worker restoration scratch includes FP32 slabs, columns and rounded
  chunks and FP64 weighted terms and sums.
- **Host copies:** cropping HCC_001's padded logits leaves a strided 335 MiB
  view. NumPy 2.5.4's `ndarray.take` normalizes its input to C-contiguous
  storage ([source](https://github.com/numpy/numpy/blob/v2.5.4/numpy/_core/src/multiarray/item_selection.c#L223-L237)),
  so each restoration worker made a full copy when gathering a z slab. HCC_063
  already returns contiguous logits. The final single-window batch and these
  copies explain why the scan with fewer slices had the larger process peak. The
  plane-range gather removes the copies.

### Paired cap sweep

No cap qualified. Median peak process footprint fell by 44.2% to 69.0%, and
every full-run interval lay above the allowed +3%. The fastest cap on both CTs
was 2 GiB, with full-run intervals of +16.59% to +21.70% on HCC_001 and +19.07%
to +27.67% on HCC_063.

Setup: the full runner used the column-gather implementation, before the
plane-range gather, on the M1 Max setup above. The five candidates set the cache
limit just around inference. Six counted rounds ran in balanced order, with a
separate warmup per setting and CT, and each scan ran in a fresh process. The
table reports medians and 96.9% paired sign intervals for full-run time relative
to the uncapped run. macOS `time -lp` measured wall time and lifetime peak
physical footprint. The runner reported inference time and peak MLX allocation.

| HCC-TACE-Seg CT | Cache limit | Full run (s) | Inference (s) | Peak MLX (GiB) | Peak process footprint (GiB) | Footprint change | Paired full-run interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HCC_001 | Uncapped | 14.490 | 11.936 | 6.455 | 21.359 | — | — |
| HCC_001 | 0 MiB | 19.170 | 16.660 | 6.455 | 6.621 | −69.0% | +29.50% to +34.43% |
| HCC_001 | 256 MiB | 17.835 | 15.326 | 6.455 | 6.779 | −68.3% | +19.85% to +26.19% |
| HCC_001 | 512 MiB | 17.365 | 14.836 | 6.455 | 7.039 | −67.0% | +17.47% to +26.05% |
| HCC_001 | 1 GiB | 17.735 | 15.220 | 6.455 | 7.290 | −65.9% | +20.96% to +23.85% |
| HCC_001 | 2 GiB | 17.145 | 14.623 | 6.455 | 8.863 | −58.5% | +16.59% to +21.70% |
| HCC_063 | Uncapped | 36.715 | 34.116 | 6.455 | 16.643 | — | — |
| HCC_063 | 0 MiB | 51.340 | 48.761 | 6.455 | 7.016 | −57.8% | +34.90% to +43.27% |
| HCC_063 | 256 MiB | 47.675 | 45.102 | 6.455 | 7.190 | −56.8% | +26.19% to +35.36% |
| HCC_063 | 512 MiB | 46.915 | 44.343 | 6.455 | 7.443 | −55.3% | +26.23% to +32.54% |
| HCC_063 | 1 GiB | 47.175 | 44.600 | 6.455 | 7.690 | −53.8% | +26.90% to +31.08% |
| HCC_063 | 2 GiB | 45.875 | 43.282 | 6.455 | 9.281 | −44.2% | +19.07% to +27.67% |

All 70 capped masks, including warmups, matched the corresponding uncapped
`mask.nii.gz` files byte for byte. The uncapped, 0 MiB, 256 MiB, 512 MiB and
1 GiB runs all reported exactly 6,931,518,304 bytes of peak MLX memory. The
2 GiB cap reached a maximum 97.5 KiB higher on each CT.

### Remaining memory with a 2 GiB cap

One diagnostic run per CT applied a 2 GiB cap during inference and traced NumPy
allocations during restoration. Both written masks matched their uncapped
diagnostic outputs byte for byte.

- **Footprint peaks:** the largest sampled footprints occurred during inference,
  at 8.84 GiB on HCC_001 and 9.28 GiB on HCC_063. Each peak sample had 4.90 GiB
  of live MLX allocations and 1.42 GiB in the MLX cache. The allocator
  high-water mark was 6.46 GiB on both scans.
- **Restoration copies:** the trace found eight simultaneous 335 MiB copies on
  HCC_001, totaling 2.62 GiB at the z-slab gather. HCC_063 made zero
  full-volume copies at that gather. The largest sum of NumPy allocations
  created during restoration was 2.82 GiB on HCC_001 and 0.29 GiB on HCC_063.
  The plane-range gather removes those copies.

## Options measured and left out

Two further changes were measured against `548efc0` in the same six-pair setup.
Both kept the stitched logits and the written masks bit for bit.

- **Reusing centered values in instance normalization** (saves one mean and one
  subtraction per normalization): peak MLX memory rose from 6.46 GiB to 7.25 GiB
  on HCC_001 and to 7.70 GiB on HCC_063. Full-process time rose from 14.86 s to
  15.50 s and from 38.05 s to 39.57 s.
- **Blending the previous window batch on the host while Metal runs the next:**
  96.9% paired intervals for inference time of −3.97% to +0.65% on HCC_001 and
  −3.45% to +0.21% on HCC_063, which does not clear the 2% band. Peak MLX
  memory went from 6.455 GiB to 6.469 GiB.

## Metal inference profile

HCC_063 at float32 on an M5 Max takes a median 15.10 s per process, 12.84 s of
it in inference and stitching, with 6.46 GiB peak MLX allocation and 16.77 GiB
median peak process footprint. The run used SwinUNETR 0.4.1 (`f963a57`) and the
released checkpoint above, in 18 batches of four 96³ windows. Three fresh
processes were timed after one uncounted warmup.

| Stage | Median (s) | Range (s) |
| --- | ---: | ---: |
| Full process | 15.10 | 14.90–15.11 |
| Inference and stitching | 12.84 | 12.76–12.88 |
| Postprocessing and writing | 1.27 | 1.26–1.31 |

### GPU trace

A separate Metal System Trace in Xcode 27.2 counted 14.22 s of GPU work over
the 16.47 s span between the first and last GPU intervals. The process ran GPU
work for 86.3% of that span and queued behind other processes for 0.5%. The
host reported Fair thermal state during the trace.

- **Convolutions:** the two leading float32 implicit-GEMM 3D convolution kernels
  (`bm64_bn64_bk16` and `bm32_bn32_bk16`) accounted for 39.2% of attributed
  Shader Timeline duration on a warmed synthetic batch of four windows. A
  separate Instruments named table also ranked the two convolution variants
  first. SwinUNETR splits the deep same-padded 3D convolutions into 12-plane
  output slabs with a one-plane halo on either side. Those `mx.conv3d` calls
  include aligned FP32 channels that dispatch to implicit GEMM at batch size
  four ([MLX 0.32.5 3D convolution dispatch](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/conv.cpp#L1029-L1084)).
- **Copies:** the two leading copy kernels took 12.4%.
- **Attribution:** these are interval sums joined to shader names by
  program-counter range.

To reproduce: benchmark `swin_unetr_mlx.run` across fresh processes with one
warmup and three counted runs, recorded alongside `/usr/bin/time -lp`. For the
kernel profile, load the same network, evaluate an FP32 linspace from zero to
one shaped `(4, 1, 96, 96, 96)`, warm one forward pass, evaluate 12 more, and
capture the workload under Xcode Metal System Trace with Performance Limiters
counters.

## Shared spacing grid

SwinUNETR uses the shared spacing-grid planner with the bundle's interpolation
arithmetic. The planner preserves the output grid on the recorded axial,
flipped and oblique MONAI cases.

- **Sampler comparison:** the two bilinear samplers on cropped logits gave the
  same labels and affines on all three cases. The restored float32 scores
  differed at 31, 2 and 5 channel-voxel entries, respectively. A generated near
  tie produces a different winning label.
- **Full export:** HCC_063 matched the pre-change NIfTI byte for byte.
- **Oblique crop:** a 256 × 232 × 25 crop of HCC_063 with an 18° oblique affine
  produced 147 × 133 × 31 logits on the model grid. Restoration from the strided
  logits gave exactly the same mask voxels and written affine as the pre-change
  code.
