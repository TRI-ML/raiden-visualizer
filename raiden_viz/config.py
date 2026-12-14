"""Runtime configuration, read from environment with sensible defaults."""

import os
from pathlib import Path

# Default S3 root under which task/episode folders live. Overridable so the same
# viewer can point at other raw dataset roots.
#   s3://<bucket>/<prefix>/<task>/<episode>/{metadata.json, cameras/*.svo2, robot_data.npz}
S3_BUCKET = os.environ.get("RAIDEN_S3_BUCKET", "tri-ml-datasets-uw2")
S3_PREFIX = os.environ.get("RAIDEN_S3_PREFIX", "tri-yam/raw").strip("/")
AWS_REGION = os.environ.get("RAIDEN_AWS_REGION", "us-west-2")

# Datasets the viewer can browse. Each has a distinct on-disk format handled by a
# dedicated source adapter (see sources.py). "kind" selects the adapter.
#   raiden:  <prefix>/<task>/<episode>/{metadata.json, cameras/*.svo2, robot_data.npz}
#   raiden_rollouts: the same files under <prefix>/<lead dirs…>/<task>/rollout_NNNN (yam-eval policy rollouts)
#   yam:     <prefix>/<task>/episode_<uuid>/<mcap_name>  (one Foxglove-protobuf MCAP)
#   lerobot: <prefix>/<task>[/<subdir>]/{meta,data,videos}  (LeRobot v3.0: packed parquet + video)
# argus: Zheyuan Hu's Argus sub-task labels (geyan/argus mirror, see argus.py) shown when an episode has no native labels.
# origin: "tri" = collected at TRI, "open" = public open-source dataset, "purchased" = bought from a vendor
# (shown as a chip on the catalog cards and the dataset page; user, 2026-10-31).
# embodiments: robots in the set, shown as pills; when absent (worldengine) they are derived from the LeRobot
# info.json robot_type values and persisted in the stats summary (sources.EMBODIMENT_LABEL maps them).
SOURCES = [
    # The raiden teleop prefix is split in two sources (user, 2026-10-31): "Raiden" = the legacy corpus, "Raiden 2.0" =
    # the harvest data collected through the yam-eval console against Task Hub tasks (sources.is_harvest_task).
    {"id": "raiden", "arms": 2, "origin": "tri", "embodiments": ["YAM"], "label": "Raiden", "kind": "raiden", "bucket": S3_BUCKET, "prefix": S3_PREFIX,
     "split": "legacy"},
    {"id": "raiden2", "arms": 2, "origin": "tri", "embodiments": ["YAM"], "label": "Raiden 2.0", "kind": "raiden", "bucket": S3_BUCKET, "prefix": S3_PREFIX,
     "split": "harvest"},
    {"id": "yam", "arms": 2, "origin": "open", "embodiments": ["YAM"], "label": "XDOF", "kind": "yam", "bucket": S3_BUCKET,
     "prefix": "yam_raw/2026_03_30_zed", "mcap_name": "output.mcap"},
    # YAM teleop recorded on the russet station (Apr-Jun 2026), uploaded from ~/data/raw with 0000-style episode
    # ids. FROZEN since 2026-07-01 (17 tasks, 1,000 episodes): new teleop lands in tri-yam/raw only. 8 of its tasks
    # (BlockOnBlockRightArmYAM, PlaceBikeRotorToolOnRotor, Sort_objects_lf, stirpot, ...) are byte-for-byte copies
    # of the same episodes in the Raiden source (identical metadata timestamps); the other 9 (Baseline*, CMU_DryRun*,
    # TRIAdversarial1, flip_soup_can_*) exist only here. Same raiden .svo2 layout, so the raiden adapter.
    {"id": "yam_russet", "arms": 2, "origin": "tri", "embodiments": ["YAM"], "label": "YAM (russet, 2026-04..06 mirror)", "kind": "raiden", "bucket": S3_BUCKET, "prefix": "yam_datasets/raw"},
    # rfm_rl policy ROLLOUTS recorded on russet (rfm_rl_rollout). Identical
    # raiden .svo2 layout (metadata.json + cameras/*.svo2 + robot_data.npz);
    # metadata.json carries an extra rollout_info block that the raiden adapter
    # ignores. See raiden-rfm-flow-policy work.
    # Raiden Rollouts (raiden_datasets/rollouts, 2 episodes) removed from the viewer (user, 2026-10-31); keep for reference
    # {"id": "rollouts", "arms": 2, "origin": "tri", "embodiments": ["YAM"], "label": "Raiden Rollouts", "kind": "raiden", "bucket": S3_BUCKET, "prefix": "raiden_datasets/rollouts"},
    # yam-eval policy rollouts (recorded by the yam-robot vibe daemon, uploaded by the eval console): the raiden
    # layout nested under <run>_<step>/<task>/rollout_NNNN (Vibe) and <formal_id>/<run>_<step>/<task>/rollout_NNNN
    # (ranked evals, yam-eval PR #368); `depth` = dir levels above <task>. metadata.json carries rollout_info,
    # verdict and the score block (model label, prompt, judge source, station). 2026-12-13: 28 run dirs, 520
    # rollout dirs (519 with metadata.json); two under pi05_yam_st_PlaceTeaBagInTeapot_h32_66699_19999/place_teabag/
    # {success,failure}/rollout_N sit one level too deep for depth 1 and are listed as the bogus episodes "success"
    # and "failure" instead. Eval-session (ic-*) recordings land mostly in eval_rollouts/fe-*, a few (~66) here.
    {"id": "policy_rollouts", "arms": 2, "origin": "tri", "embodiments": ["YAM"], "label": "Policy rollouts", "kind": "raiden_rollouts",
     "bucket": S3_BUCKET, "prefix": "tri-yam/policy_rollouts", "depth": 1},
    # Eval rollouts: the ranked-eval tree (2026-12-13: 30 fe-* sessions, 103 runs, 9 Task Hub tasks, 2,239 rollouts,
    # every one at depth 2) plus the rollouts of the eval SESSIONS (eval_sessions/<station>/<eval_id>/eval_session.json,
    # 508 sessions / 2,655 rows), resolved via the row's recording_s3 or the vibe History record (sources.RolloutSource).
    # Most session rows (~1,800) point back INTO this fe-* tree, so the same recording is listed twice: once as
    # fe-…::<run>::rollout_N under the CamelCase task and once as <eval_id>::<run>::rollout_N under the snake_case task
    # (hosted total 4,418 for ~2,300 distinct recordings). ~66 rows point at policy_rollouts/ instead.
    {"id": "eval_rollouts", "arms": 2, "origin": "tri", "embodiments": ["YAM"], "label": "Eval rollouts", "kind": "raiden_rollouts",
     "bucket": S3_BUCKET, "prefix": "tri-yam/eval_rollouts", "depth": 2,
     "sessions_prefix": "tri-yam/eval_sessions", "history_prefix": "tri-yam/vibe_history"},
    # ASPIRE rollouts: the vibe History sessions that exist ONLY as History recordings (vibe_history.py). The daemon
    # writes <station>/<session_id>/{record.json, poster.jpg, <camera>.mp4, agentic_trace.jsonl, ...} for every run
    # (3,613 sessions 2026-12-13); the ~2,830 with a full raiden recording (record.recording_s3) are already the
    # policy_rollouts / eval_rollouts episodes, so only the 779 without one are listed: 658 ASPIRE System 2 runs
    # (family_key simbench, GPT-6.2 Astra on the CAP tools, agentic trace) + 121 Vibe runs that never recorded. No
    # robot_data.npz anywhere here. Tasks from ic_context.target.task (9 Task Hub tasks + Untagged).
    {"id": "aspire_rollouts", "arms": 2, "prod": False, "origin": "tri", "embodiments": ["YAM"], "label": "ASPIRE rollouts",
     "kind": "vibe_history", "bucket": S3_BUCKET, "prefix": "tri-yam/vibe_history"},
    # ABC-130k: the full open-source YAM dataset (xdof/Amazon). Same Foxglove-MCAP
    # format as the yam source but with episode.mcap files, newer topic names
    # (/<cam>, -state) and H.265 video — all handled by the yam adapter/decoder.
    {"id": "abc130k", "arms": 2, "origin": "open", "embodiments": ["YAM"], "annotation_sidecar": True,
     "argus": {"tables": "geyan/argus/argus_labels/abc130k/abc_v1/tables_v3ar", "repo_prefix": "abc130k_t"}, "label": "ABC-130k (train)", "kind": "yam", "bucket": S3_BUCKET,
     "prefix": "vla_foundry_datasets_test/raw_datasets_bot/abc-130k/data/train", "mcap_name": "episode.mcap"},
    # The public yam_public/ABC-130k mirror carries a val split (same episode.mcap
    # layout + content as the train mirror above, 189 tasks) that our train-only
    # source doesn't expose. Same yam adapter.
    {"id": "abc130k_val", "arms": 2, "origin": "open", "embodiments": ["YAM"], "annotation_sidecar": True,
     "argus": {"tables": "geyan/argus/argus_labels/abc130k/abc_val_v1/tables_v3ar", "repo_prefix": "abc130k_val_t"}, "label": "ABC-130k (val)", "kind": "yam", "bucket": S3_BUCKET,
     "prefix": "yam_public/ABC-130k/data/val", "mcap_name": "episode.mcap"},
    # The xdof VENDOR bucket copy of the zed collection — carries inline
    # /subtask-annotation labels (which the tri-ml mirror lacks). Readable only via
    # the manip-cluster SSO profile (see BUCKET_PROFILES).
    {"id": "xdof_zed", "arms": 2, "origin": "purchased", "embodiments": ["YAM"], "label": "YAM (xdof zed)", "kind": "yam", "bucket": "xdof-yam-data",
     "prefix": "2026_03_30_zed", "mcap_name": "output.mcap", "requires_access": True,
     # Per-episode sidecar JSON (camera intrinsics/distortion + episode fields) that
     # ships alongside the MCAPs under this prefix, keyed by the episode uuid. The
     # MCAP carries no intrinsics, so this is the only calibration for xdof.
     "metadata_prefix": "metadata_202507"},
    # WorldEngine: the public YAM dataset — a set of LeRobot v3.0 datasets (one per
    # task folder under this prefix). Packed parquet timeseries + AV1 video, handled
    # by the lerobot adapter. Each task's episode instructions + subtask labels come
    # from the parquet, so no sidecar is needed. (Formerly at yam_public/bimanual-dataset
    # with id yam_bimanual; renamed + relocated to yam_public/WorldEngine 2026-07.)
    {"id": "worldengine", "arms": 2, "origin": "open", "label": "WorldEngine", "kind": "lerobot",
     "bucket": S3_BUCKET, "prefix": "yam_public/WorldEngine"},
    # MolmoAct2 bimanual YAM: a SINGLE LeRobot v3.0 dataset at the prefix root
    # (meta/data/videos directly under it, no per-task subfolders), ~32k episodes
    # across 34 internal tasks. Handled by the single-root lerobot adapter, which
    # groups episodes by their dataset task label. 3 cams (left/right/top), AV1.
    {"id": "molmoact2_yam", "arms": 2, "origin": "open", "embodiments": ["YAM"], "label": "MolmoAct2 Bimanual YAM", "kind": "lerobot_single",
     "argus": {"tables": "geyan/argus/argus_labels/molmo/molmo_v1/tables", "repo": "molmo_yam_v3", "join": "index"},
     "bucket": S3_BUCKET, "prefix": "yam_public/MolmoAct2-BimanualYAM"},
    # Zheyuan's Argus mirror also holds LeRobot v3 copies of public corpora (geyan/argus/data/<pool>/<repo>/{meta,data,
    # videos}); each repo is a "task" folder for the lerobot adapter. Argus label repos are named after the task folder.
    # RealOmni (UMI bimanual, 3 sessions: 65.9k + 13k + 589k episodes, 2 wrist cams, 30 Hz).
    {"id": "realomni", "arms": 2, "origin": "open", "label": "RealOmni", "kind": "lerobot",
     "argus": {"tables": "geyan/argus/argus_labels/realomin/realomin_v1/tables", "repo": "{task}", "join": "index"},
     "bucket": S3_BUCKET, "prefix": "geyan/argus/data/realomin_v3ar"},
    # DROID (Franka Panda, 15 Hz, 3 cams): droid_full 72k episodes + droid_full_lowres 18.9k; Argus labels exist for the
    # low-res copy (droid_lowres_v1) only.
    {"id": "droid", "arms": 1, "origin": "open", "label": "DROID", "kind": "lerobot",
     "argus": {"tables": "geyan/argus/argus_labels/droid/droid_lowres_v1/tables", "repo": "{task}", "join": "index"},
     "bucket": S3_BUCKET, "prefix": "geyan/argus/data/droid_v3ar"},
    # AgiBot World: 2026 release (G2, 235 task repos) and the beta (A2D, 205 task repos); head + two hand cams, 30 Hz.
    {"id": "agibot26", "arms": 2, "origin": "open", "label": "AgiBot World 2026", "kind": "lerobot",
     "bucket": S3_BUCKET, "prefix": "geyan/argus/data/agibot26_v3ar"},
    {"id": "agibot_beta", "arms": 2, "origin": "open", "label": "AgiBot World (beta)", "kind": "lerobot",
     "bucket": S3_BUCKET, "prefix": "geyan/argus/data/agibot_beta_v3ar"},
    # HABIT: dual Franka Panda, 10.5k episodes / 63 tasks in one repo, 10 Hz, front + two wrist cams.
    {"id": "habit", "arms": 2, "origin": "open", "label": "HABIT", "kind": "lerobot",
     "bucket": S3_BUCKET, "prefix": "geyan/argus/data/habit_v3ar"},
    # Isaac sim datasets from raiden_sim2real (scripted experts on the YAM twin). Each
    # dataset folder s3://tri-yam/sim_datasets/<name>/ holds the source h5 + dataset
    # card, and a LeRobot v3.0 copy under its `lerobot/` subdir (native 128x128, 30 Hz,
    # 3 cams scene/left_wrist/right_wrist, 14-D joint state + absolute joint actions),
    # written by raiden_sim2real's h5_to_lerobot_v30_h264 exporter as H.264 yuv420p with
    # ONE EPISODE PER VIDEO FILE — so the adapter's stream-copy fast path applies and
    # no episode is ever transcoded. Folders without a lerobot/ subdir (part files that
    # keep only their card) are skipped by list_tasks.
    {"id": "yam_sim", "arms": 2, "prod": False, "origin": "tri", "embodiments": ["YAM"], "label": "YAM Sim (Isaac twin)", "kind": "lerobot",
     "bucket": "tri-yam", "prefix": "sim_datasets", "subdir": "lerobot"},
    # Sergey's raiden-aspire-sim demos (ASPIRE sim rig, MuJoCo): LeRobot v3.0, one dataset per task folder
    # (raiden_aspire_sim_<Task>_ood/{meta,data,videos}), 100 episodes each for SortUtensils and PlaceTeaBagInTeapot,
    # 30 Hz, AV1, cams top/left_wrist/right_wrist, robot_type yam_bimanual. The 50-episode first cut is the sibling
    # prefix without `v2/`. Another bucket, so it registers only where readable (requires_access); dev-only like yam_sim.
    # state/action are 20-D EE (left/right flange xyz + rot6d + fraction_open), joint_state/joint_action 14-D like yam_sim
    # (embodiments.CONVENTIONS["aspire_sim"]).
    {"id": "aspire_sim", "arms": 2, "prod": False, "origin": "tri", "embodiments": ["YAM"], "label": "YAM Sim (ASPIRE rig)", "kind": "lerobot",
     "bucket": "scratch-tri-global", "prefix": "sergey-zakharov/raiden-aspire-sim/v2/optimized_home", "requires_access": True},
    # CAM team bucket (LBM account 682769330988, us-east-1). Its policy trusts our SSO role but not the hosted task
    # roles, so these register only where readable (requires_access). HIW-500: BitRobot's humanoids-in-the-wild
    # set (CC-BY-4.0), one LeRobot v3.0 repo at the prefix root, Unitree G1, 29-D joint state, head + two wrist cams.
    {"id": "hiw500", "arms": 2, "origin": "open", "embodiments": ["Unitree G1"], "label": "HIW-500 (Unitree G1)", "kind": "lerobot_single",
     "bucket": "robotics-cam-data", "prefix": "external_datasets/hiw-500/lerobot", "requires_access": True},
    # CAM's own Unitree G1 + Dex3 hands collection, one LeRobot v3.0 repo per task (28-D joint state, two head cams).
    # Sibling folders left out: brainco/wbt (other hands) and dex1 (v2.1).
    {"id": "g1_dex3", "arms": 2, "origin": "tri", "embodiments": ["Unitree G1"], "label": "Unitree G1 Dex3 (CAM)", "kind": "lerobot",
     "bucket": "robotics-cam-data", "prefix": "platform/unitree_g1_dex3/unitree_lerobot/dex3", "requires_access": True},
    # TRI LBM spartan real-robot teleop (bimanual Panda), see lbm.py. The LBM bucket (account 682769330988) has
    # 1,195 task dirs, most of them config stubs; `tasks` is the browsed allow-list ("all" walks the whole tree).
    # Real branch only (`real/bc/teleop`), the sim branch is never listed. Readable from the SSO role and the
    # aws-anthony-1 instance role, not from the hosted Fargate tasks (requires_access hides it there).
    {"id": "lbm_real", "arms": 2, "prod": False, "origin": "tri", "embodiments": ["Franka (bimanual)"], "label": "LBM (real teleop)",
     "kind": "lbm", "bucket": "robotics-manip-lbm", "prefix": "efs/data/tasks", "requires_access": True,
     "tasks": ["AssembleBaconSandwich", "AssembleEggSandwich", "AssembleBabyBottle", "FoldTowel", "AddBeansToSalad",
               "PutOrangeInCenterOfTable", "PickAndPlaceBox", "BimanualVacuumTeaLeaves"]},
    # Chen's copy of one LBM task (533 real episodes, station ruggles) in our own account — same layout.
    {"id": "lbm_bikerotor", "arms": 2, "prod": False, "origin": "tri", "embodiments": ["Franka (bimanual)"], "label": "LBM bike rotor (real)",
     "kind": "lbm", "bucket": "chen-lbm-bikerotor-share", "prefix": "", "tasks": "all", "requires_access": True},
]

# Ge's "webbed" AnyData export of the UW YAM teleop corpora: one folder per dataset, a split_all.json
# manifest + per-camera tar shards of ~48 steps (see webbed.py). One source; each dataset is a "task".
WEBBED_DATASETS = [
    "key_unlock_bc", "key_insertion_and_unlock", "self_repair_gripper_bc",
    "self_repair_gripper_dagger_maniflow_r1_operator", "self_repair_gripper_dagger_maniflow_r2_operator",
    "self_repair_gripper_yellow_screw_holder_bc", "plug_usb_bc", "plug_usb_new_gripper_dagger_r1",
    "plug_white_usb_cable", "put_pen_into_bag_V3_newfinger", "put_pen_into_bag_merged",
    "put_pen_into_bag_new_finger_dagger_maniflow_r1", "put_pen_into_bag_umigripper_dagger_pi05_r1",
    "put_plate_to_rack_v4_521", "put_plate_to_rack_v4_neural_light_200", "kitchen_full",
    "kitchen_full_no_put_plate", "kitchen_rack_combo", "kitchen_put_spoon", "stack_cup_neural_light",
    "clean_up_table_V2_neural_light_1245", "organize_the_table_fork_spoon_merged",
]
SOURCES.append({"id": "webbed", "arms": 2, "origin": "open", "embodiments": ["YAM"], "label": "UW YAM", "kind": "webbed", "bucket": S3_BUCKET,
                "prefix": "geyan/anydata/cv_webbed/videos", "split": "split_all__IKDLA_48",
                "datasets": [f"{n}_seg48" for n in WEBBED_DATASETS]})

# Episodes a task shows by default: a stable random sample (seeded by source/task, the pick is kept as a
# small JSON so it never changes and can be pre-rendered: `python -m raiden_viz.warm --featured`).
# "show all" lists the rest on demand.
FEATURED_N = int(os.environ.get("RAIDEN_FEATURED_N", "5"))   # 5 per task (user, 2026-10-31); was 10

# Sources to drop entirely at startup, by id. A deployed container cannot reach a
# source that depends on a local SSO profile (see BUCKET_PROFILES): get_sources()
# would filter it anyway, but only after a live S3 probe against a bucket the task
# role has no path to, on every /api/sources call. Naming it here skips that.
DISABLED_SOURCES = {
    s.strip() for s in os.environ.get("RAIDEN_DISABLED_SOURCES", "").split(",") if s.strip()
}
SOURCES = [_s for _s in SOURCES if _s["id"] not in DISABLED_SOURCES]

# Buckets that require a specific AWS profile (SSO) rather than the default
# credentials/instance-role. The xdof vendor bucket is granted to the
# Robotics-LBM-PowerUserAccess role in acct 682769330988 (the 'manip-cluster'
# profile), not to the default puget role or the EC2 instance role.
import json as _json
BUCKET_PROFILES = _json.loads(os.environ.get("RAIDEN_BUCKET_PROFILES", "{}")) or {
    "xdof-yam-data": os.environ.get("RAIDEN_XDOF_PROFILE", "manip-cluster"),
}

# Local cache for downloaded .svo2 files and transcoded .mp4 clips. Decoding is
# expensive, so results are memoized on disk keyed by the S3 object's ETag+size.
# Honors CACHE_DIR (the shared convention used by other TRI viewers, e.g. AnyFile
# maps a persistent EBS volume there) with RAIDEN_CACHE_DIR taking precedence.
CACHE_DIR = Path(
    os.environ.get("RAIDEN_CACHE_DIR")
    or os.environ.get("CACHE_DIR")
    or "/tmp/raiden_viz_cache"
)

# The robot teachers: the people collecting teleop data as their job, as opposed to
# researchers recording ad-hoc episodes. The overview's Tasks card can narrow to just
# the tasks they worked on, so "what did we actually collect for training" isn't
# buried among one-off test tasks. Matched case-insensitively against
# metadata.json's teacher_name. Update here as the roster changes.
ROBOT_TEACHERS = [t.strip() for t in os.environ.get(
    "RAIDEN_ROBOT_TEACHERS", "Fredy,Emma,Derick,Rudy").split(",") if t.strip()]

HOST = os.environ.get("RAIDEN_HOST", "0.0.0.0")
PORT = int(os.environ.get("RAIDEN_PORT", "8080"))

# Cap on cache size (GB); oldest clips are evicted past this. 0 disables eviction.
# Kept modest by default: the deploy host's disk is shared with other work, so
# the cache must stay bounded well under free space.
CACHE_MAX_GB = float(os.environ.get("RAIDEN_CACHE_MAX_GB", "8"))

# Durable second cache tier. Decoding an episode costs a 200-880 MB S3 download plus
# an ffmpeg pass, so the result is worth keeping somewhere that outlives the host:
# the local CACHE_DIR is per-container and dies on every redeploy. Empty bucket =
# tier disabled = exactly the pre-existing local-only behaviour, which is what keeps
# a laptop checkout and the aws-anthony-1 box working unchanged.
DERIVED_BUCKET = os.environ.get("RAIDEN_DERIVED_BUCKET", "")
# On-demand clip decodes running at once per container. A crawler decoding thousands of non-featured abc130k_val
# episodes OOM-looped the hosted dev task (2026-11-01); hosted (derived bucket set) defaults to 2, elsewhere unlimited.
MAX_DECODES = int(os.environ.get("RAIDEN_MAX_DECODES", "2" if DERIVED_BUCKET else "0"))
# Largest LeRobot task meta a container loads cold (episode rows). RealOmni's realomin_s3 has 589k rows and loading it
# for one page view OOMed the 8 GB hosted task; warmed episodes never need the meta, so hosted (derived bucket set)
# refuses the cold load above this size with a 422, elsewhere unlimited.
MAX_COLD_META_EPISODES = int(os.environ.get("RAIDEN_MAX_COLD_META_EPISODES", "200000" if DERIVED_BUCKET else "0"))
DERIVED_PREFIX = os.environ.get("RAIDEN_DERIVED_PREFIX", "derived").strip("/")
# Presigned-URL lifetime. Long enough to scrub through a clip, short enough that a
# copied link is not a durable handle to dataset content.
DERIVED_URL_TTL = int(os.environ.get("RAIDEN_DERIVED_URL_TTL", "3600"))

# Build the catalog cards at STARTUP rather than on the first request. Nothing else
# touches /api/catalog — the load balancer only polls /api/health — so without this
# the cold-cache scan is paid by whoever opens the dashboard first, which in a
# deployed environment is a colleague rather than the person who deployed. Set
# RAIDEN_WARM_CATALOG=0 for a laptop checkout, where scanning every source on
# import is not what you want.
# Log level for the raiden_viz loggers. Nothing else configures logging, so without
# app.py's _configure_logging the logger has no handler at all and Python's
# lastResort fallback emits WARNING and above only — which silently dropped every
# INFO line, including the catalog warmup confirmation.
LOG_LEVEL = os.environ.get("RAIDEN_LOG_LEVEL", "INFO").strip().upper()

# How long a source's overview() is reused. It walks every task listing every
# episode — roughly 130 paginated LIST calls cross-region on the largest source —
# and nothing cached it, so every dataset click paid it again. Long enough that
# browsing never re-lists, short enough that new episodes surface promptly.
OVERVIEW_TTL_S = float(os.environ.get("RAIDEN_OVERVIEW_TTL_S", "300"))

# Extra ffmpeg args every decode/encode call starts with. The job runner (jobs.py) sets RAIDEN_FFMPEG_THREADS=1 for
# its children so background warms leave a core to the API process; the server itself leaves it unset.
FFMPEG_THREADS = ["-threads", os.environ["RAIDEN_FFMPEG_THREADS"]] if os.environ.get("RAIDEN_FFMPEG_THREADS") else []

# Start every source's FULL per-episode scan at boot. That scan backs the episode
# filter, and nothing started it: a user clicked the button and then watched it —
# ~51 minutes on the largest source. Deploying at a quiet hour only helps if the
# scan happens at that hour too.
#
# OFF by default, unlike the catalog warmup: this is hours of S3 work at every
# boot, which is right for a deployed container and wrong for a laptop checkout.
# Deployed environments opt in via RAIDEN_WARM_SCANS=1.
WARM_SCANS_ON_START = os.environ.get("RAIDEN_WARM_SCANS", "0").strip().lower() in (
    "1", "true", "yes",
)

WARM_CATALOG_ON_START = os.environ.get("RAIDEN_WARM_CATALOG", "1").strip().lower() not in (
    "0", "false", "no", "",
)

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Boot-time scan warmup. Every deploy starts with an empty CACHE_DIR, so without a
# durable copy the full per-episode scan (51 min on the largest source at 32 threads)
# re-ran after every deploy and, with 8 sources at once, starved clip requests on the
# 2-vCPU task for minutes. A finished scan is now persisted to the derived tier and
# reused while fresh; a real rescan runs one source at a time on a few threads.
SCAN_WORKERS = int(os.environ.get("RAIDEN_SCAN_WORKERS", "32"))
SCAN_WARMUP_WORKERS = int(os.environ.get("RAIDEN_SCAN_WARMUP_WORKERS", "4"))
SCAN_WARMUP_PAUSE_S = float(os.environ.get("RAIDEN_SCAN_WARMUP_PAUSE_S", "0.05"))
SCAN_PERSIST_TTL_S = float(os.environ.get("RAIDEN_SCAN_PERSIST_TTL_S", str(3 * 86400)))

# LeRobot sources answer browse/overview/stats from S3-resident index artifacts in the
# derived tier (built once, read per container). The per-source index self-refreshes
# in the background once older than this, so a dataset uploaded without a rebuild
# still shows up; warm/rebuild endpoints refresh it immediately.
SOURCE_INDEX_TTL_S = float(os.environ.get("RAIDEN_SOURCE_INDEX_TTL_S", str(6 * 3600)))
