from __future__ import annotations


BAD_BATCH_SCHEMA_VERSION = 2

# Stored as small integers in DataLoader batches. Keep this mapping stable so old
# captures remain interpretable if selection implementations change later.
CONTEXT_SELECTION_MODES = {
    "padding": -1,
    "random": 0,
    "nearest": 1,
    "local_nearest": 2,
    "local_random": 3,
    "local_farthest": 4,
    "h3": 5,
    "h3_global": 6,
}
