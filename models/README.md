# Model checkpoints

- `integrated_spatiotemporal_trained_on_baseline_seed42.pt`: primary model
  trained on original-FARSITE labels.
- `integrated_spatiotemporal_trained_on_coupled_seed42.pt`: primary model
  trained on wind-fire-coupled FARSITE labels.

Both checkpoints store the model state, optimizer-independent architecture
metadata, training seed, label source, and best validation-IoU epoch. They are
loaded by `scripts/evaluate_integrated_model.py`.

