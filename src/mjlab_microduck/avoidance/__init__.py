"""Local obstacle avoidance for the simulated MicroDuck. Never outputs joint targets."""

TASK = "Mjlab-Avoidance-A1-Flat-MicroDuck"
WEIGHTS = dict(progress=5., passage=2., finish=7., stop=2., near=-.08, rejected=-.02,
               change=-.006, danger=-12., timeout=-3., refused=-.01)
EXPERIMENT = "microduck_avoidance_a1"
BODIES = {
    "velocity-sym-v1": "926f39a56f7da60f739b0a168bdcdbd03af7a3c41eb6d93d813d4794f05b9af9",
    "sitstand-level-v3": "8ffab2d1143e401514f0018672dc6983597038f900a498d58572996a314730f4",
    "standup-alldir-v3": "9d51ee0e433ed657b8b507bfe843403adea887b75f8a42040ee254db89a8a451",
}
SHAPE = (3, 5, 8, 8)  # newest first, channel, row, left to right
RESTART_SPEED = .16
LAUNCH_TICKS = 14
MAX_AGE = 100  # measured frame expires at 100 ms
FEATURES = ("frame_age_s:3", "gyro_rad_s:3", "projected_gravity:3", "head_joint_delta_rad:4",
            "previous_twist:3", "requested_forward_m_s:1", "measured_opening_rad:1",
            "first_launch:1", "gyro_yaw_rad:1", "drive_ticks:1", "rest_ticks:1")
DIM = 3 * 5 * 64 + sum(int(term.split(":")[1]) for term in FEATURES)
SIGNATURE = dict(task=TASK, channels=["distance_m", "valid", "empty", "vertical", "lateral"],
                 layout="history,channels,rows,columns", frames=3, features=list(FEATURES),
                 observation=DIM, output=["vx_m_s", "vy_m_s", "yaw_rad_s"],
                 limits=[.2, .12, .3], frequency=50, substeps=4, proposal="opening-offset-v5",
                 actions=["stop", "center", "inner", "outer"], adjustment_rad=.03,
                 selection="sum-identical-twists", bend_yaw_rad=.55, bend_speed_m_s=.16,
                 safety="C2-flat-panels-v3", restart="gyro-after-straight", frozen=BODIES,
                 restart_speed_m_s=RESTART_SPEED, launch_ticks=LAUNCH_TICKS,
                 decision="learned-corridor-odds", frame_age_limit_ms=MAX_AGE,
                 evidence=["near", "buffer", "clear", "unknown"],
                 approach_half_width_m=.60, approach_range_m=1.20, approach_age_ms=240)


def in_path(distance, vertical, lateral, route):
    """Project measured rays on the current course. Route has a trailing singleton."""
    import torch

    forward = (1-vertical.square()-lateral.square()).clamp_min(0.).sqrt()
    offset = route.cos()*lateral - route.sin()*forward
    half_width = torch.where(route == 0., .45, .225)
    return (distance*offset).abs() <= half_width


def launch_right(route, initial, yaw):
    """Respect the measured opening. On a straight restart, shift against accumulated yaw."""
    return (route < 0.) | ((route == 0.) & ~initial & (yaw > 0.))


def in_bend(route, yaw, drive):
    """Use signed gyro progress, never proximity to the hidden exit."""
    return (drive >= LAUNCH_TICKS) & (route.sign()*yaw >= SIGNATURE["bend_yaw_rad"])
