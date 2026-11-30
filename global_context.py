"""Uniform sampling from existing split indexes without joining or copying them."""
import numpy as np


class GlobalRowPool:
    def __init__(self, parts):
        self.parts = tuple(p for p in parts if len(p))
        self.size = sum(map(len, self.parts))

    def __getitem__(self, index):
        for part in self.parts:
            if index < len(part):
                return part[index]
            index -= len(part)
        raise IndexError(index)

    def take(self, positions):
        if len(self.parts) == 1:
            part = self.parts[0]
            if isinstance(part, range):
                return part.start + part.step * positions
            return part[positions]
        rows = np.empty(len(positions), dtype=np.int64)
        offset = 0
        for part in self.parts:
            stop = offset + len(part)
            mask = (positions >= offset) & (positions < stop)
            rows[mask] = part[positions[mask] - offset]
            offset = stop
        return rows

    def sample(self, rng, count, *, replace=False):
        positions = rng.choice(self.size, size=count, replace=replace)
        return self.take(positions)

    def filtered_sample(self, rng, count, eligible):
        """Sample without replacement. Even a nearly empty filter uses bounded memory."""
        # Fast path: a uniform draw conditional on every sampled row being eligible.
        rows = self.sample(rng, min(count, self.size))
        if eligible(rows).all():
            return rows
        # Re-draw uniformly from all eligible rows, keeping the lowest random
        # priorities across bounded chunks (including previously rejected draws).
        kept = np.empty(0, dtype=np.int64)
        priorities = np.empty(0)
        for part in self.parts:
            for start in range(0, len(part), 8192):
                block = part[start:start + 8192]
                if isinstance(block, range):
                    block = np.asarray(block, dtype=np.int64)
                block = block[eligible(block)]
                keys = np.concatenate((priorities, rng.random(len(block))))
                candidates = np.concatenate((kept, block))
                selected = np.argsort(keys)[:count]
                kept, priorities = candidates[selected], keys[selected]
        return kept
