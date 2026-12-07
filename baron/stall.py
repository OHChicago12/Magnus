import math

def estimate_alpha_deg(phi, theta, psi, v_north, v_east, v_down):
    """Estimate angle of attack by rotating GPS velocity into the plane's own frame."""
    cp, sp = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cy, sy = math.cos(psi), math.sin(psi)
    u = ct*cy*v_north + ct*sy*v_east - st*v_down
    w = (cp*st*cy + sp*sy)*v_north + (cp*st*sy - sp*cy)*v_east + cp*ct*v_down
    return math.degrees(math.atan2(w, u))

def alpha_with_band(phi, theta, psi, v_north, v_east, v_down, wind=None, max_wind=15.0):
    """Return (alpha estimate, ± uncertainty) in degrees. Pass wind=(north, east, ...) if known."""
    if wind is not None:
        v_north -= wind[0]
        v_east -= wind[1]
        max_wind = 2.0
    alpha = estimate_alpha_deg(phi, theta, psi, v_north, v_east, v_down)
    speed = math.sqrt(v_north**2 + v_east**2 + v_down**2)
    band = math.degrees(math.atan2(max_wind, max(speed, 1.0)))
    return alpha, band

def stall_status(alpha, band, stall_alpha=15.0):
    """'ok', 'caution' (might be stalled), or 'stall' (definitely past it)."""
    if alpha - band >= stall_alpha:
        return "stall"
    if alpha + band >= stall_alpha:
        return "caution"
    return "ok"