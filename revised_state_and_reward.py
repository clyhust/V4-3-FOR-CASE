import numpy as np

# Define global IoTD positions — must match those in UAV.py
IOTD_POS = np.array([
    [50, 50, 0], [75, 150, 0], [100, 100, 0], [100, 250, 0], [150, 150, 0]
])

# ----------------------------------------------------------------------
# 1.  Augment the raw 13-D state with task–related engineered features
# ----------------------------------------------------------------------
def revise_state(s: np.ndarray) -> np.ndarray:
    """
    Input
    -----
    s : (13,) float32/float64
        Raw state:
          0-2  – UAV-A (x,y,z)
          3-5  – UAV-B (x,y,z)
          6-10 – AoI of IoTD-1…5
          11   – cumulative energy UAV-A
          12   – cumulative energy UAV-B

    Returns
    -------
    updated_s : (23,) ndarray
        [ raw 13-D | engineered 10-D ]
    """
    # Separate the pieces
    uav_a = s[0:3]
    uav_b = s[3:6]
    aoi   = s[6:11]
    e_a, e_b = s[11], s[12]

    def dist(a, b):
        return np.linalg.norm(a - b, ord=2)

    inter_uav_dist = dist(uav_a, uav_b)

    dists_a = np.linalg.norm(IOTD_POS - uav_a, axis=1)
    dists_b = np.linalg.norm(IOTD_POS - uav_b, axis=1)
    d_a_min = dists_a.min()
    d_b_min = dists_b.min()
    d_a_mean = dists_a.mean()
    d_b_mean = dists_b.mean()

    max_aoi  = aoi.max()
    mean_aoi = aoi.mean()
    aoi_std = aoi.std()
    energy_balance = e_a - e_b
    e_total = e_a + e_b

    engineered = np.array([
        inter_uav_dist,  # 13
        d_a_min,         # 14
        d_b_min,         # 15
        max_aoi,         # 16
        mean_aoi,        # 17
        energy_balance,  # 18
        d_a_mean,        # 19
        d_b_mean,        # 20
        aoi_std,         # 21
        e_total,         # 22
    ], dtype=s.dtype)

    return np.concatenate([s, engineered])


# ------------------------------------------------------------------
# 2.  Intrinsic reward function
# ------------------------------------------------------------------
def intrinsic_reward(updated_s: np.ndarray) -> float:
    """Heuristic shaping reward based on AoI, energy and geometry."""
    mean_aoi = updated_s[17]
    energy_balance = updated_s[18]
    d_a_mean = updated_s[19]
    d_b_mean = updated_s[20]
    aoi_std = updated_s[21]
    e_total = updated_s[22]

    inter_uav_dist = updated_s[13]
    d_a_min = updated_s[14]
    d_b_min = updated_s[15]

    # weights for each component
    w_aoi = 1.0
    w_aoi_std = 0.5
    w_energy = 1e-3
    w_energy_balance = 1e-3
    w_d2iot_min = 1e-3
    w_d2iot_mean = 5e-4
    w_duav = 5e-3

    reward = -(
        w_aoi * mean_aoi
        + w_aoi_std * aoi_std
        + w_energy * e_total
        + w_energy_balance * abs(energy_balance)
        + w_d2iot_min * (d_a_min + d_b_min)
        + w_d2iot_mean * (d_a_mean + d_b_mean)
        + w_duav * inter_uav_dist
    )

    return float(reward)
