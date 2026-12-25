"""Torch-free sagittal reflection for the 61-D actor and 14-D action.

Apply each permutation first, then multiply by the signs. The same tables
are used for PPO augmentation and for the opt-in simulated line tracker.
See tasks/symmetry.py for the joint-axis conventions.
"""

# Within a 14-joint block: left (0-4) <-> right (9-13), midline (5-8) fixed
JOINT_PERM: list[int] = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]

# Signs applied AFTER permutation for each joint position
JOINT_SIGN: list[float] = [-1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1]

# Full 61-dim actor obs permutation (all command slots mirror in place)
OBS_PERM: list[int] = (
    [0, 1, 2]                           # base_ang_vel (indices unchanged)
    + [3, 4, 5]                         # projected_gravity
    + [6 + j for j in JOINT_PERM]     # joint_pos
    + [20 + j for j in JOINT_PERM]    # joint_vel
    + [34 + j for j in JOINT_PERM]    # last_action
    + [48, 49, 50]                      # twist command
    + [51, 52, 53, 54]                  # head command
    + [55, 56, 57, 58, 59, 60]          # body command
)

# Full 61-dim sign vector
OBS_SIGN: list[float] = (
    [-1.0, 1.0, -1.0]   # base_ang_vel: negate roll, yaw
    + [1.0, -1.0, 1.0]  # projected_gravity: negate gy
    + JOINT_SIGN       # joint_pos
    + JOINT_SIGN       # joint_vel
    + JOINT_SIGN       # last_action
    + [1.0, -1.0, -1.0] # twist: negate lin_vel_y, ang_vel_z
    + [1.0, 1.0, -1.0, -1.0]  # head: negate head_yaw, head_roll
    + [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]  # body: negate y, roll, yaw
)
