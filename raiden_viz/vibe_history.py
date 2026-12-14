"""ASPIRE rollouts: the yam-robot vibe History sessions that exist ONLY as History recordings.

Layout: ``<prefix>/<station>/<session_id>/{record.json, poster.jpg, reset_frame.jpg, <camera>.mp4, agentic_trace.jsonl,
simbench_station_episode.json, simbench_run/…}``. The daemon writes one such dir per Vibe / eval run; runs that ALSO
produced a full raiden recording (``record.json.recording_s3`` set) are browsed as policy_rollouts / eval_rollouts,
so this source keeps only the sessions without one: the ASPIRE System 2 runs (``family_key == "simbench"``, agentic
GPT-6.2 Astra on the CAP tools) and the Vibe runs that never recorded. There is no robot_data.npz: the state and
action section is empty by design, the mp4s are the daemon's own H.264 captures and are served as they are.

Tasks are the Task Hub task of the eval (``ic_context.target.task``; the record's own ``task`` / ``task_label`` are
null on every session here); sessions with neither go under ``Untagged``. Episodes are ``<station>::<session_id>``
("::" survives the URL path like the rollout sources' ids). The index (one record.json GET per session, ~3.6k) goes
through Source._swr: persisted in the derived tier, served stale while one background thread rebuilds it."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import cache, s3
from .sources import Source

log = logging.getLogger(__name__)

SEP = "::"
UNTAGGED = "Untagged"
# the only files a session dir is read for (skills / README / plugin files beside them are ignored)
POSTER, TRACE = "poster.jpg", "agentic_trace.jsonl"
TRACE_KINDS = ("text", "call", "end")      # tool results are long and repeat the call; the step list skips them


def task_of(rec: dict) -> str:
    ic = rec.get("ic_context") or {}
    return ((ic.get("target") or {}).get("task")) or rec.get("task") or rec.get("task_label") or UNTAGGED


def _iso(unix) -> str | None:
    return datetime.fromtimestamp(float(unix), timezone.utc).isoformat() if unix else None


def trace_steps(rec: dict) -> list[dict]:
    """The agentic trace as the viewer's {t, text} annotations, timed against the camera clips (``video.*.t0``,
    else the session start) so the existing language-label track lines them up with the video."""
    steps = rec.get("agentic_trace") or []
    t0s = [v.get("t0") for v in (rec.get("video") or {}).values() if isinstance(v, dict) and v.get("t0")]
    t0 = min(t0s) if t0s else rec.get("started") or 0
    out = []
    for e in steps:
        if not isinstance(e, dict) or e.get("kind") not in TRACE_KINDS or e.get("ts") is None:
            continue
        if e["kind"] == "call":
            text = f"call {e.get('tool') or '?'} {e.get('args') or ''}"
        else:
            text = e.get("text") or e["kind"]
        out.append({"t": round(max(0.0, float(e["ts"]) - float(t0)), 3), "text": str(text)[:200]})
    return out


class VibeHistorySource(Source):
    INDEX_KEY = "vibe_history_v1"

    # ---- index ----
    def _index(self) -> dict[str, dict]:
        return self._swr(self.INDEX_KEY, self._build_index)["sessions"]

    def _build_index(self) -> dict:
        ls = lambda p: s3.list_dirs(p, bucket=self.bucket)   # noqa: E731
        with ThreadPoolExecutor(max_workers=32) as pool:
            stations = ls(self.prefix)
            ids = [(st, sid) for st, sids in zip(stations, pool.map(lambda st: ls(f"{self.prefix}/{st}"), stations))
                   for sid in sids]
            recs = pool.map(lambda p: s3.try_get_json(f"{self.prefix}/{p[0]}/{p[1]}/record.json", bucket=self.bucket), ids)
            sessions = {}
            for (st, sid), rec in zip(ids, recs):
                if not rec or rec.get("recording_s3"):
                    continue          # no record (aborted) / has a raiden recording (an eval_rollouts episode)
                sessions[f"{st}{SEP}{sid}"] = self._row(st, rec)
        log.info("%s: %d of %d History sessions have no raiden recording", self.id, len(sessions), len(ids))
        return {"sessions": sessions}

    @staticmethod
    def _row(station: str, rec: dict) -> dict:
        video = rec.get("video") or {}
        cams = [c for c in rec.get("cameras") or [] if isinstance(video.get(c), dict) and video[c].get("file")]
        return {"task": task_of(rec), "station": station, "timestamp": _iso(rec.get("started")),
                "duration_s": rec.get("duration_s"), "status": rec.get("verdict") or rec.get("pedal_verdict"),
                "model": rec.get("model"), "family": rec.get("family_key") or rec.get("family"),
                "operator": rec.get("operator"), "cameras": cams, "poster": rec.get("poster") or POSTER,
                "n_trace": sum(1 for e in rec.get("agentic_trace") or [] if isinstance(e, dict) and e.get("kind") in TRACE_KINDS)}

    def _session(self, task: str, episode: str) -> dict:
        row = self._index().get(episode)
        if row is None or row["task"] != task:
            raise FileNotFoundError(f"no History session {task}/{episode}")
        return row

    def _key(self, episode: str, name: str) -> str:
        return f"{self.prefix}/{episode.replace(SEP, '/')}/{name}"

    # ---- browsing ----
    def list_tasks(self) -> list[str]:
        return sorted({r["task"] for r in self._index().values()})

    def list_episodes(self, task: str) -> list[str]:
        idx = self._index()
        return sorted((e for e, r in idx.items() if r["task"] == task), key=lambda e: idx[e]["timestamp"] or "")

    def episode_time(self, task, episode):
        return self._session(task, episode)["timestamp"]

    def episode_facts(self, task):
        return {e: {"timestamp": r["timestamp"], "status": r["status"]} for e, r in self._index().items() if r["task"] == task}

    def _build_overview(self) -> dict:
        ov = super()._build_overview()
        ov["stations"] = sorted({r["station"] for r in self._index().values()})
        return ov

    def episode_detail(self, task, episode):
        row = self._session(task, episode)
        rec = s3.get_json(self._key(episode, "record.json"), bucket=self.bucket)
        knobs = rec.get("knobs") or {}
        return {
            "source": self.id, "task": task, "episode": episode,
            "instruction": rec.get("prompt"), "status": row["status"],
            "metadata": {"station_name": row["station"], "teacher_name": rec.get("operator"), "control": "policy",
                         "duration_s": rec.get("duration_s"), "timestamp": row["timestamp"], "verdict": row["status"],
                         "control_hz": knobs.get("control_hz"), "num_annotations": row["n_trace"] or None,
                         # shown by the frontend's rollout card (model / family / prompt / policy / checkpoint)
                         "label": rec.get("label"),
                         "rollout_info": {"family": row["family"], "prompt": rec.get("prompt"), "policy": rec.get("model"),
                                          "config_name": rec.get("run"), "ckpt": rec.get("ckpt_path"),
                                          "verdict": row["status"]},
                         "end_reason": rec.get("end_reason"), "eval_id": rec.get("eval_id"), "origin": rec.get("origin"),
                         "session_id": rec.get("session_id"), "video": rec.get("video")},
            "calibration": None,
            "cameras": [{"name": c, "has_video": True, "eyes": ["left"]} for c in row["cameras"]],
            "robot": None,                      # History sessions carry no robot_data.npz
            "annotations": trace_steps(rec),
        }

    # ---- clips: the daemon's own H.264 mp4s, pulled once and served as they are (no decode) ----
    def video_cache_name(self, task, episode, camera, eye):
        row = self._session(task, episode)
        if camera not in row["cameras"]:
            raise FileNotFoundError(f"camera {camera!r} not found in {task}/{episode}")
        return f"vh_{episode.replace(SEP, '_')}_{camera}.mp4"

    def video_path(self, task, episode, camera, eye) -> Path:
        name = self.video_cache_name(task, episode, camera, eye)
        # remote=False: a source object, durable in its own bucket (see cache.get_or_create)
        return cache.get_or_create(name, lambda dst: s3.download(self._key(episode, f"{camera}.mp4"), dst, bucket=self.bucket),
                                   remote=False)

    def poster_path(self, task, episode, camera, eye) -> Path:
        row = self._session(task, episode)   # one poster per session (its poster_camera frame), used for every tile
        return cache.get_or_create(f"vh_{episode.replace(SEP, '_')}_poster.jpg",
                                   lambda dst: s3.download(self._key(episode, row["poster"]), dst, bucket=self.bucket),
                                   remote=False)

    # ---- stats ----
    def _stat_cache_key(self, task, episode):
        return None          # the record is built from the index, nothing to memoise

    def episode_stat(self, task, episode):
        r = self._session(task, episode)
        return {"task": task, "episode": episode, "num_cameras": len(r["cameras"]), "duration_s": r["duration_s"],
                "robot_frames": None, "robot_hz": None, "status": r["status"], "station": r["station"],
                "teacher": r["operator"], "control": "policy", "timestamp": r["timestamp"],
                "has_annotations": bool(r["n_trace"]), "n_annotations": r["n_trace"], "robot_type": "yam",
                "model": r["model"], "family": r["family"]}
