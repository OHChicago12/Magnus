from baron.wind import WindEstimator
from baron.stall import alpha_with_band, stall_status

class Baron:
    def __init__(self, stall_alpha=15.0, g_max=3.8, g_min=-1.5):
        self.wind = WindEstimator()
        self.stall_alpha = stall_alpha
        self.g_max = g_max
        self.g_min = g_min

    def update(self, phi, theta, psi, v_north, v_east, v_down, g_load):
        """Feed one set of sensor readings; returns the advice message for Magnus."""
        self.wind.update(v_north, v_east, v_down)
        wind = self.wind.trusted()
        alpha, band = alpha_with_band(phi, theta, psi, v_north, v_east, v_down, wind=wind)
        if g_load > self.g_max or g_load < self.g_min:
            g_status = "over"
        elif g_load > 0.8 * self.g_max or g_load < 0.8 * self.g_min:
            g_status = "caution"
        else:
            g_status = "ok"
        return {
            "alpha": alpha,
            "alpha_band": band,
            "stall": stall_status(alpha, band, self.stall_alpha),
            "g_load": g_load,
            "g_status": g_status,
            "wind_trusted": wind is not None,
        }