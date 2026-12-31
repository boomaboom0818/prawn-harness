"""Portable H5 reference for validating native KV layouts, not a production allocator."""

GLOBAL = frozenset((5, 11, 17, 23, 29))
WINDOW = 4096
LAYERS = 30
KV_HEADS = 3
HEAD_DIM = 128


def visible(layer, length):
    """Absolute positions visible to the last query after length tokens."""
    if layer not in range(LAYERS) or length < 0:
        raise ValueError("Invalid H5 layer or sequence length")
    return range(0 if layer in GLOBAL else max(0, length - WINDOW), length)


def slot(layer, position):
    if layer not in range(LAYERS) or position < 0:
        raise ValueError("Invalid H5 layer or position")
    return position if layer in GLOBAL else position % WINDOW


def bf16_bytes(length):
    rows = sum(len(visible(layer, length)) for layer in range(LAYERS))
    return rows * 2 * KV_HEADS * HEAD_DIM * 2


def reusable_prefix(cached, incoming):
    """Single sequence, same model and template. No snapshots of evicted local rows."""
    shared = 0
    for old, new in zip(cached, incoming):
        if old != new:
            break
        shared += 1
    if shared < len(cached) and len(cached) > WINDOW:
        # A rewind may need local context that the ring already overwrote.
        return 0
    return shared
