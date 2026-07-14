# Reproducibility protocol

## Controlled comparison

The comparison changes only the simulator label source. Ignition coordinates,
landscape, wind and moisture assignments, simulation duration, hourly sampling,
raster grid, scenario split, neural architecture, optimizer, loss, and
evaluation procedure are held fixed.

## Primary model

- Static/environmental branch: 16 channels, consisting of six spatial layers,
  nine environmental maps, and one valid-data mask.
- Dynamic branch: three historical one-channel fire masks.
- Temporal encoder: ConvLSTM with 16 hidden channels.
- Alignment: spatial-channel gated alignment.
- Fusion: two-head multi-head cross-attention on a 6 x 6 token grid.
- Decoder: convolutional U-Net decoder with skip connections.
- Output: one-channel next-hour burned-probability map.
- Loss: BCEWithLogits plus soft Dice, both with unit weight.
- BCE positive-class weight: not used.
- Optimizer: Adam with learning rate 0.001.
- Maximum training: 100 epochs, batch size 8.
- Early stopping: validation IoU, patience 20, minimum delta 0.0001.
- Threshold: 0.5.
- Reported main-model seed: 42.

## Reproduction sequence

1. Install Git LFS and pull all NPZ/checkpoint objects.
2. Create the Conda environment.
3. Run `python scripts/verify_package.py`.
4. Evaluate the supplied checkpoints with
   `python scripts/evaluate_integrated_model.py`.
5. Re-train both variants with `run_reproduction.ps1` or
   `run_reproduction.sh`.
6. Compare regenerated tables with `results/main_model/`.

## Important limitations

- The primary integrated model currently has one complete reported seed per
  label source. Multi-seed repetition is recommended before final publication.
- Different target-size distributions can influence IoU and F1. The coupled
  simulations are substantially smaller on average, so label difficulty and
  simulator formulation are not fully separable without area-matched analyses.
- The legacy external pilot does not evaluate the integrated primary model.
- Final simulator reproducibility requires confirmation of the exact coupled
  executable, source commit, compiler settings, and binary checksum.

