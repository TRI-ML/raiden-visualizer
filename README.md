# Robot Datasets Viewer

A lightweight web viewer for **YAM robot datasets** stored on S3 — teleop
demonstrations, policy rollouts, and public releases — across several on-disk
formats. Browse a catalog of every dataset, drill into tasks and episodes, play
the camera recordings, and inspect metadata, annotations, calibration, and robot
trajectories, all from a browser with no local downloads.

![screenshot](docs/screenshot.png)

## What it browses

The viewer speaks to multiple **sources** (each an S3 root in a known layout),
handled by a per-format adapter. Adding another dataset in a supported layout is
a one-line config entry.

| Source | Label | Kind | Layout |
| --- | --- | --- | --- |
| `raiden` | Raiden | `raiden` | `tri-yam/raw/<task>/<episode>/{metadata.json, cameras/*.svo2, robot_data.npz}`, legacy tasks only (`split: legacy`) |
| `raiden2` | Raiden 2.0 | `raiden` | same prefix, the Task Hub harvest tasks collected through the yam-eval console (`split: harvest`, `sources.is_harvest_task`) |
| `yam` | XDOF | `yam` | `yam_raw/2026_03_30_zed/<task>/<episode>/output.mcap` |
| `yam_russet` | YAM (russet, 2026-04..06 mirror) | `raiden` | `yam_datasets/raw`, frozen 2026-07-01; 8 of 17 tasks duplicate Raiden episodes |
| `policy_rollouts` | Policy rollouts | `raiden_rollouts` | `tri-yam/policy_rollouts/<run>_<step>/<task>/rollout_NNNN` (depth 1), yam-eval Vibe rollouts |
| `eval_rollouts` | Eval rollouts | `raiden_rollouts` | `tri-yam/eval_rollouts/fe-<ts>/<run>_<step>/<Task>/rollout_NNNN` (depth 2) + the eval sessions' rollouts (`tri-yam/eval_sessions`, resolved via `recording_s3` / `tri-yam/vibe_history`) |
| `aspire_rollouts` | ASPIRE rollouts | `vibe_history` | `tri-yam/vibe_history/<station>/<session_id>/{record.json, poster.jpg, <camera>.mp4, agentic_trace.jsonl}` — History sessions WITHOUT a raiden recording (ASPIRE System 2 / simbench + unrecorded Vibe runs); no state & action, dev-only |
| `abc130k` | ABC-130k (train) | `yam` | `<prefix>/<task>/<episode>/episode.mcap` |
| `abc130k_val` | ABC-130k (val) | `yam` | ABC-130k val split, same layout |
| `xdof_zed` | YAM (xdof zed) | `yam` | vendor bucket `xdof-yam-data` (access-gated); inline subtask labels + `metadata_202507` sidecars |
| `worldengine` | WorldEngine | `lerobot` | `yam_public/WorldEngine/<task>/{meta,data,videos}` |
| `molmoact2_yam` | MolmoAct2 Bimanual YAM | `lerobot_single` | `yam_public/MolmoAct2-BimanualYAM/{meta,data,videos}` (one dataset, grouped by internal task) |
| `realomni` | RealOmni | `lerobot` | `geyan/argus/data/realomin_v3ar/<repo>/…` (UMI bimanual, 3 repos) |
| `droid` | DROID | `lerobot` | `geyan/argus/data/droid_v3ar/<repo>/…` (Franka, 1 arm) |
| `agibot26` | AgiBot World 2026 | `lerobot` | `geyan/argus/data/agibot26_v3ar/<repo>/…` |
| `agibot_beta` | AgiBot World (beta) | `lerobot` | `geyan/argus/data/agibot_beta_v3ar/<repo>/…` |
| `habit` | HABIT | `lerobot` | `geyan/argus/data/habit_v3ar/<repo>/…` (dual Franka) |
| `yam_sim` | YAM Sim (Isaac twin) | `lerobot` | `s3://tri-yam/sim_datasets/<name>/lerobot/{meta,data,videos}` (dev-only; folders without `lerobot/` skipped) |
| `aspire_sim` | YAM Sim (ASPIRE rig) | `lerobot` | `s3://scratch-tri-global/sergey-zakharov/raiden-aspire-sim/v2/optimized_home/<name>/{meta,data,videos}` (dev-only, access-gated; 20-D EE state/action + 14-D joint_state/joint_action) |
| `hiw500` | HIW-500 (Unitree G1) | `lerobot_single` | `robotics-cam-data` bucket (access-gated) |
| `g1_dex3` | Unitree G1 Dex3 (CAM) | `lerobot` | `robotics-cam-data` bucket (access-gated) |
| `lbm_real` | LBM (real teleop) | `lbm` | `robotics-manip-lbm/efs/data/tasks/<Task>/…/real/bc/teleop` (access-gated, task allow-list) |
| `lbm_bikerotor` | LBM bike rotor (real) | `lbm` | `chen-lbm-bikerotor-share` (access-gated) |
| `webbed` | UW YAM | `webbed` | `geyan/anydata/cv_webbed/videos/<name>_seg48/split_all__IKDLA_48/{split_all.json, metadata_shared.json, chunk_*/episode_*/<camera>/<start>_<end>.tar}` (22 UW datasets, one task each) |

Access-gated sources (`requires_access`) register only where the host can list their bucket; `prod: False`
sources are hidden in the Prod feature set. Labels and prefixes are the ones in `raiden_viz/config.py`.

Seven adapter kinds cover these:

- **`raiden`** — ZED `.svo2` recordings + `robot_data.npz` + `metadata.json`
  (optionally `calibration_results.json`).
- **`raiden_rollouts`** — the raiden layout nested under `depth` lead dirs
  (`<run>/<task>/rollout_NNNN`); episode ids carry the lead dirs joined by `::`.
  With `sessions_prefix` it also lists eval-session rollouts (`sources.RolloutSource`).
- **`yam`** — one Foxglove-protobuf MCAP per episode (H.264/H.265 video +
  RobotState/GripperState + optional `/subtask-annotation`).
- **`lerobot`** — LeRobot v3.0, one self-contained dataset **per task folder**
  under the prefix (packed parquet timeseries + video), optionally one level down
  at `<task>/<subdir>/` (`"subdir"` in the spec; folders without it are skipped).
- **`lerobot_single`** — LeRobot v3.0, a **single** dataset at the prefix root;
  its tens of thousands of episodes are grouped by their internal task label.
- **`lbm`** — TRI LBM spartan `observations.npz` teleop, read by HTTP range (`lbm.py`).
- **`webbed`** — Ge's AnyData `cv_webbed` export of the UW YAM datasets: one
  dataset per task, listed by a `split_all.json` manifest; each episode is cut
  into ~48-step tar shards per camera, each holding an rgb mp4 (one frame per
  30 Hz step, muxed at 10 fps), a float32 depth `.npz` (mm), the lowdim `.npz`
  (state/action (F,32), prompt) and intrinsics. The first view of an episode
  downloads every shard (8 in parallel), re-times and concatenates the rgb into
  one 30 fps mp4 per camera plus a turbo-colormapped depth mp4 (`<cam>_depth`),
  and keeps a robot summary + the shard boundaries (ticks under the scrubber);
  these go through the same cache tiers as every other derived clip.

For each episode the viewer renders the video, a metadata panel, subtask
annotations (where present), per-signal robot trajectory plots, and — for
calibrated `.svo2` sources — a calibration summary with an alignment overlay.

## The catalog (landing page)

The home page is a **dataset catalog**: cross-dataset aggregate stats (total
datasets / episodes / tasks / hours / annotated) plus one card per dataset
showing its format, episode & task counts, total duration, camera names, and
whether it carries subtask annotations. A **Compare datasets** bar chart toggles
between Episodes / Hours / Tasks across all datasets. Click a card to open that
dataset's browser.

Per-dataset "deep" summaries (durations, per-task counts, sample-probed
annotation status) are computed in the background and cached to disk, so the
landing page loads instantly and fills in as scans finish — even for the large
sources (ABC-130k is ~130k episodes).

## The `.svo2` decode (no ZED SDK required)

The `.svo2` files are **MCAP containers**, not opaque ZED blobs. The image
channel (`.../side_by_side`) carries an **H.264 Annex-B** elementary stream —
one MCAP message per frame, each payload prefixed with an 8-byte header
(`uint32 total_len`, `uint32 h264_len`):

```
[total_len][h264_len][ h264_len bytes of Annex-B ][ trailing ]
```

`raiden_viz` concatenates the H.264 payloads across frames, hands the raw stream
to `ffmpeg`, crops to a single eye (the stream is side-by-side stereo, e.g.
2560×720 → two 1280×720 eyes), and muxes to a web-streamable MP4. So the only
dependencies are `mcap` (pip) and `ffmpeg` — **the proprietary ZED SDK is not
needed**. The `yam` MCAP source decodes similarly (stream-copy H.264,
transcode H.265→H.264); LeRobot sources transcode **AV1→H.264**, trimmed to each
episode's `[from_ts, to_ts]` window within a shared packed video file — unless the
source file is already H.264 4:2:0 **and** holds exactly that one episode, in which
case it is stream-copied (no decode). `yam_sim` is exported that way on purpose, so
its clips cost a ~1 MB download and a remux, never a transcode.

Decoded clips are cached on disk (keyed by the S3 ETag) so repeat views are
instant.

## Running

Requirements: `ffmpeg` on PATH, AWS credentials with read access to the bucket,
and [`uv`](https://github.com/astral-sh/uv). LeRobot sources also need `pyarrow`
(declared in `pyproject.toml`).

```bash
./run.sh                      # serve on 0.0.0.0:8080
RAIDEN_PORT=9000 ./run.sh     # custom port
```

### In a container

```bash
docker build -t yam-data-visualizer .
docker run --rm -p 8080:8080 \
  -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_SESSION_TOKEN \
  yam-data-visualizer
```

`ffmpeg`/`ffprobe` are baked in. The container runs as a non-root user with the
decode cache at `/cache`; mount a volume there to keep it across restarts.

Then open `http://<host-ip>:8080/`. Links are shareable via the URL hash
(`#<source>/<task>/<episode>`); the bare root shows the catalog.

## Configuration (environment variables)

| Var | Default | Meaning |
| --- | --- | --- |
| `RAIDEN_S3_BUCKET` | `tri-ml-datasets-uw2` | default S3 bucket for built-in sources |
| `RAIDEN_S3_PREFIX` | `tri-yam/raw` | prefix for the default `raiden` source (raw episodes moved here from `raiden_datasets/raw` on 2026-09-14) |
| `RAIDEN_AWS_REGION` | `us-west-2` | bucket region |
| `RAIDEN_HOST` | `0.0.0.0` | bind host |
| `RAIDEN_PORT` | `8080` | bind port |
| `RAIDEN_CACHE_DIR` | `/tmp/raiden_viz_cache` | disk cache for decoded video + catalog summaries |
| `RAIDEN_CACHE_MAX_GB` | `8` | cache size cap (LRU eviction; `0` disables) |
| `RAIDEN_FEATURED_N` | `5` | episodes per task in the default (featured) browse list |
| `RAIDEN_BUCKET_PROFILES` | `{}` | JSON map of bucket → AWS profile, for access-gated buckets |

The set of sources is defined in `raiden_viz/config.py` (`SOURCES`). A source
flagged `requires_access` auto-hides on hosts whose credentials can't read its
bucket.

### Featured episodes

Every task's browse list shows a stable random sample of `RAIDEN_FEATURED_N`
(default 5) episodes — the "featured" ones — with a "show all" link for the
rest. The pick is seeded on `<source>/<task>`, stored once as a small JSON in the
cache tiers, and is what `warm --featured` pre-renders, so a dataset's default
view is instant while the rest still renders on demand. The pick is kept while
its episodes exist and the task has not grown or shrunk by more than 20 %;
past that it is re-sampled (and the catalog preview, which renders a featured
episode, follows).

### Pre-rendering clips (`raiden_viz.warm`)

```bash
RAIDEN_DERIVED_BUCKET=tri-rse-yam-data-visualizer-prod-derived \
  uv run python -m raiden_viz.warm --source yam_sim --task plate_rack_front2_tbl   # or --all
  uv run python -m raiden_viz.warm --source webbed --all --featured                # any source: featured only
```

`--featured` works for every source kind: it renders each task's featured
episodes (detail + every camera clip and poster) through the normal
`episode_detail()`/`video_path()` path. Skip it for sources whose episodes are
hundreds of MB each (ABC-130k, the raw YAM MCAPs) unless the box has the disk.

Produces every episode × camera clip of a LeRobot task through the normal
`video_path()` path and, with the derived tier configured, publishes it there — so
the deployed app answers each first view with a 302 to a presigned URL instead of a
decode. Run it from any box whose credentials can read the source bucket and write
the derived bucket (same `RAIDEN_DERIVED_BUCKET`/`RAIDEN_DERIVED_PREFIX` as the
deployment). Idempotent; re-run after adding episodes.

## HTTP API

All dataset browsing is **source-scoped** under `/api/sources/{sid}/…`, where
`sid` is a source id from the table above.

### Top level

| Endpoint | Returns |
| --- | --- |
| `GET /api/sources` | the sources readable on this host (`id`, `label`, `kind`) |
| `GET /api/catalog` | catalog for the landing page: cross-dataset aggregates + one summary card per dataset (counts, format, duration, cameras, annotation status). Serves cached cards instantly; kicks off background builds for any not yet computed (`building: true`) |
| `POST /api/catalog/{sid}/rebuild` | force-recompute one dataset's catalog summary |
| `GET /api/health` | liveness + the configured source ids |

### Per-source (`/api/sources/{sid}`)

| Endpoint | Returns |
| --- | --- |
| `GET …/overview` | dataset-wide summary: task/episode counts, stations, per-task breakdown (incl. each task's `collected_start`/`collected_end`), region |
| `GET …/stats?full=` | per-episode stat records for the charts (`full=true` scans every episode; otherwise a sampled pass with coverage reported) |
| `POST …/scan` | start (or resume) a cached background full scan of every episode's cheap stats — the data behind the episode filter — returning an immediate snapshot |
| `GET …/scan` | progress + accumulated records of an in-flight/finished scan (404 if none started) |
| `GET …/task-teachers` | `{task: {teacher: {episodes, seconds}}}` + the robot-teacher roster, for the Tasks card's robot-teacher filter (reuses the cached teacher scan; `supported=false` where the format records no teacher) |
| `GET …/tasks` | task names |
| `GET …/tasks/{task}/episodes?all=` | the task's featured episodes (`total` = task size, `featured` = true when it is a sample); `all=1` lists every episode, oldest first (raiden's own 0-based recording order) |
| `GET …/tasks/{task}/episode-facts` | `{episode: {timestamp, status}}` for the browse list; `{}` where a source has nothing cheap to report |
| `GET …/tasks/{task}/episodes/{episode}` | instruction, status, metadata, calibration, camera list, robot trajectory summary, subtask annotations |
| `GET …/tasks/{task}/episodes/{episode}/video?camera=&eye=left\|right` | decoded MP4 (transcodes + caches on first request) |
| `GET …/tasks/{task}/episodes/{episode}/calib?camera=` | calibration-check overlay PNG (raiden-style sources only) |

## UI

- **Catalog** (landing): aggregate stats, a Compare-datasets bar chart
  (Episodes / Hours / Tasks), and a card per dataset. The episode-browser sidebar
  is hidden here and appears once you open a dataset.
- **Dataset overview**: the S3 source path, region, aggregate counts, episode
  length histogram + length-vs-time scatter, an episode filter, and a per-task
  breakdown sortable by episode count, collection time (most recent first), or
  name. Each task row shows the dates it spans; the Collected sort is hidden for
  formats whose metadata carries no capture time (LeRobot). An All / Robot
  teachers toggle narrows the list to the tasks the robot teachers teleoperated
  (roster in `config.ROBOT_TEACHERS`, `RAIDEN_ROBOT_TEACHERS` to override); it
  appears only for raiden-format sources, which are the ones that record a
  `teacher_name`.
- **Episode filter**: facets over the cheap per-episode stats. There is
  deliberately no Task facet — one chip per task ran to 90 chips on the larger
  datasets; pick a task from the Tasks card or the sidebar instead.
- **Episode list** (sidebar): 0-based index, oldest first — the same numbering
  raiden records on disk (`0000`, `0001`, …), so an index here is the index there.
  Each row also shows the capture timestamp and a success/failure glyph where the
  source reports them.
- **Episode view**: all cameras in a grid (missing/stub cameras show a graceful
  placeholder), a shared play/scrub transport driving every tile at once, a
  metadata panel, a rollout/policy card (for rollout datasets), robot trajectory
  plots, subtask annotations, and a calibration summary.
- **Synced cursor**: while the videos play, a vertical cursor sweeps across every
  trajectory plot in lockstep with playback time.
- Links are shareable via the URL hash (`#<source>/<task>/<episode>`).

## Layout

```
raiden_viz/
  app.py           FastAPI routes (top-level + source-scoped)
  config.py        env-var config + the SOURCES table
  sources.py       source adapters: RaidenSource, YamMcapSource,
                   LeRobotSource, LeRobotSingleRootSource, WebbedSource
  catalog.py       cross-dataset catalog: background build + disk cache
  s3.py            S3 browse / fetch helpers
  svo.py           .svo2 (MCAP + H.264) -> MP4 decoder
  yam.py           YAM MCAP decode (video + robot state + annotations)
  lerobot.py       LeRobot v3.0 parse (parquet timeseries + video: probe/remux/transcode)
  webbed.py        AnyData webbed shards: manifest, tar members, rgb re-time/concat, depth colormap
  warm.py          CLI: pre-render a LeRobot task's clips, or any source's featured episodes
  robot_data.py    robot_data.npz -> plot-ready series
  calib_overlay.py calibration-check overlay renderer
  cache.py         disk cache with per-key locks + LRU eviction
static/            self-contained frontend (no build step)
```

## Hosting for others (TRI-internal)

It's deployed on **`aws-anthony-1`** (`10.161.51.218`, an EC2 box in the
TRI-internal AWS VPC) so anyone on the TRI network/VPN can reach it directly:

```
http://10.161.51.218:8080/
```

That box works because it (a) sits on the VPN-routable `10.161.x` network — the
puget dev box is on the compute subnet that laptops/VPN can't route to — and
(b) has an IAM role that already reads `tri-ml-datasets-uw2`, so no credentials
are needed on the host.

**How it's run there** — a `systemd --user` service (survives reboot via linger):

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
systemctl --user status  raiden-viz
systemctl --user restart raiden-viz
```

**Note:** the deploy dir `~/raiden_viz/` on that box is a plain file tree, not a
git checkout of this repo — pushing an update is a manual sync + restart:

```bash
rsync -az --delete --exclude '.venv/' --exclude '.git/' --exclude '__pycache__/' \
  ./ aws-anthony-1:~/raiden_viz/
ssh aws-anthony-1 'export XDG_RUNTIME_DIR=/run/user/$(id -u); systemctl --user restart raiden-viz'
```

(Static frontend edits are served from disk and picked up on refresh; only
Python changes need the restart.)

Port 8080 is open on the instance's security group to internal CIDRs
(`10.0.0.0/8`, `172.16.0.0/12`) only — not the public internet.
