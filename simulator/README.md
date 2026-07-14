# Simulator provenance

`source_snapshot/` is a snapshot of the locally available FARSITE C/C++ source
tree, excluding Visual Studio build products and caches. `SHA256SUMS.csv` records
the copied source-file hashes.

This snapshot is not yet sufficient to claim exact simulator reproducibility.
Before publication, identify the precise source revision and executable used to
generate the original and coupled perimeter archives, confirm that the coupling
path executes during each simulation step, record compiler/build settings, and
publish binary checksums. Upstream redistribution and licensing terms must also
be confirmed before making this directory public.

