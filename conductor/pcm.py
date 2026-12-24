"""A song held in memory as 16-bit samples (2026-12-23: half the size of the unpacked float32 it used to be).

Reads like the float32 array it replaces: len(), .shape, and y[a:b] gives float32 at the song's level. Never written to.
"""
import numpy as np


class Pcm16:
    dtype = np.dtype(np.float32)                 # what reading it gives
    ndim = 2

    def __init__(self, y):
        peak = float(max(abs(float(y.max())), abs(float(y.min())))) if len(y) else 0.0
        self.scale = max(peak, 1e-9) / 32767.0   # the song's own peak, so nothing clips after level matching
        self.q = np.empty(y.shape, np.int16)
        for a in range(0, len(y), 1 << 20):      # in pieces: no second full-size copy while packing
            self.q[a:a + (1 << 20)] = np.rint(y[a:a + (1 << 20)] / self.scale)

    @property
    def shape(self):
        return self.q.shape

    @property
    def nbytes(self):
        return self.q.nbytes

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        return np.multiply(self.q[i], np.float32(self.scale), dtype=np.float32)

    def __array__(self, dtype=None, copy=None):
        y = self[:]
        return y if dtype is None else y.astype(dtype, copy=False)


class Spliced:
    """A song with a built blend laid into it: `body` replaces it from `s0` on, `wash` is added after it. Holds only the
    blend; the rest is read from the song itself (2026-12-23: every blend used to copy the whole song). `lead` = samples
    of silence in front (a blend that starts before the song does)."""
    dtype = np.dtype(np.float32)
    ndim = 2

    def __init__(self, base, s0: int, body, wash=None, lead: int = 0):
        self.base, self.lead = base, int(lead)
        self._n = len(base) + self.lead
        n = min(len(body), self._n - s0)
        body = np.array(body[:n], np.float32)
        if wash is not None:
            m = min(len(wash), self._n - (s0 + n))
            if m > 0:
                body = np.concatenate([body, self._under(s0 + n, s0 + n + m) + wash[:m]])
        self.s0, self.body = int(s0), body

    @property
    def shape(self):
        return (self._n, 2)

    def __len__(self):
        return self._n

    def _under(self, a, b):
        """The song itself (with its lead of silence), samples a..b."""
        y = self.base[max(0, a - self.lead):max(0, b - self.lead)]
        z = min(b, self.lead) - a
        return np.concatenate([np.zeros((z, 2), np.float32), y]) if z > 0 else np.asarray(y, np.float32)

    def __getitem__(self, i):
        if not isinstance(i, slice):
            raise TypeError("a spliced song is read in slices")
        a, b, k = i.indices(self._n)
        if k != 1:
            raise TypeError("a spliced song is read in whole slices")
        b = max(a, b)
        e = self.s0 + len(self.body)
        if b <= self.s0 or a >= e:
            return self._under(a, b)
        if a >= self.s0 and b <= e:
            return self.body[a - self.s0:b - self.s0].copy()
        out = self._under(a, b)
        lo, hi = max(a, self.s0), min(b, e)
        out[lo - a:hi - a] = self.body[lo - self.s0:hi - self.s0]
        return out

    def __array__(self, dtype=None, copy=None):
        y = self[:]
        return y if dtype is None else y.astype(dtype, copy=False)


class Minus:
    """a - b, worked out only for the stretch that is read (the melody: the song without its drums + bass)."""

    def __init__(self, a, b):
        self.a, self.b, self._n = a, b, min(len(a), len(b))

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        lo, hi, _ = i.indices(self._n)
        return self.a[lo:hi] - self.b[lo:hi]


def pack(y):
    return None if y is None else y if isinstance(y, Pcm16) else Pcm16(y)
