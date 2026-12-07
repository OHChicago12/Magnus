import numpy as np
from collections import deque

class WindEstimator:
    def __init__(self, window=200, history=100):
        self.buf = deque(maxlen=window)
        self.hist = deque(maxlen=history)

    def update(self, v_north, v_east, v_down):
        self.buf.append((v_north, v_east, v_down))

    def estimate(self, min_spread=5.0, max_speed_var=0.03):
        """Return (wind_north, wind_east, airspeed), or None if the data isn't trustworthy."""
        if len(self.buf) < 30:
            return None
        v = np.array(self.buf)
        h = v[:, :2]
        s = np.linalg.svd(h - h.mean(axis=0), compute_uv=False)
        if s[1] / np.sqrt(len(v)) < min_spread:
            return None
        A = np.column_stack([2 * v[:, 0], 2 * v[:, 1], np.ones(len(v))])
        b = (v ** 2).sum(axis=1)
        wn, we, c = np.linalg.lstsq(A, b, rcond=None)[0]
        airspeed_sq = c + wn ** 2 + we ** 2
        if airspeed_sq <= 0:
            return None
        airspeed = float(np.sqrt(airspeed_sq))
        speeds = np.linalg.norm(v - np.array([wn, we, 0.0]), axis=1)
        if speeds.std() / airspeed > max_speed_var:
            return None
        return wn, we, airspeed

    def trusted(self, tol=3.0):
        """Like estimate(), but only returns a value once it has held steady for the whole history."""
        r = self.estimate()
        if r is None:
            self.hist.clear()
            return None
        self.hist.append(r)
        if len(self.hist) < self.hist.maxlen:
            return None
        h = np.array(self.hist)
        if np.ptp(h[:, 0]) > tol or np.ptp(h[:, 1]) > tol:
            return None
        return r