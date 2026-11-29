"""Named presets. Every number is a starting guess; see the step 2 doc for where each comes from."""

GOOD_ODO = dict(speed_scale_sigma=0.01, heading_drift_dps=0.02, speed_noise=0.05,
                heading_noise_deg=0.5)
CHEAP_ODO = dict(speed_scale_sigma=0.02, heading_drift_dps=0.05, speed_noise=0.05,
                 heading_noise_deg=0.5)

SCENARIOS = {
    # Sanity check: everything should land exactly on the corner.
    "perfect": dict(gnss=dict(sigma_m=0.0, rate_hz=10), odo=dict()),
    # Phone-grade GNSS, clear sky.
    "open_sky": dict(gnss=dict(sigma_m=2.5, rate_hz=1), odo=GOOD_ODO),
    # Tall buildings: bigger errors that persist ~10 s (multipath).
    "urban_canyon": dict(gnss=dict(sigma_m=6.0, rate_hz=1, tau_s=10.0), odo=CHEAP_ODO),
    # Same, at 10 Hz: does a faster receiver help when errors persist?
    "urban_canyon_10hz": dict(gnss=dict(sigma_m=6.0, rate_hz=10, tau_s=10.0), odo=CHEAP_ODO),
    # No fixes for the 40 m before the Larkin corner (~100-140 m along the route).
    "outage_at_larkin": dict(
        gnss=dict(sigma_m=6.0, rate_hz=1, tau_s=10.0, outages_m=[(100, 140)]), odo=CHEAP_ODO),
}
