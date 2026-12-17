"""
Train / validation / test split by recording session.

Clips recorded on the same day of the same animal share light, camera
position and behaviour, so they always go into the same split. A session is
"<subject>_<date>", with the date taken from the video file name in the BORIS
project (e.g. Obaye_MakalaH1-9_01.02.21_Cam.mp4 → Obaye_2021-02-01).

Assignment is stratified per animal and balanced on blinks (the scarce
label). For each subject, sessions are put in a fixed pseudo-random order (a
salted SHA-256 hash of the session name) and dealt out in that order:
    → test   while that brings test closer to test_fraction of the subject's blinks
    → val    while that brings val closer to val_fraction
    → train  otherwise
A subject with at least 3 sessions always gets ≥ 1 session in test and val,
and every subject keeps ≥ 1 session for training.
(A pure per-session hash threshold was tried first: with only 67 sessions it
left 3 of 5 animals without any validation session.)

The result depends only on each subject's own sessions, so adding a new
animal never moves anyone else. Adding sessions to an existing animal can;
write_split() refuses that without --force, which protects the locked test set.

    python -m src.data.split [EXPORT.xlsx] [--project X.boris] [--force]

writes data/splits.json. Re-running with more data may only add sessions;
changing an existing assignment requires --force.
"""

import argparse
import hashlib
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path

from src.data.boris import load_boris_export
from src.data.boris_project import load_media_map
from src.shared import (
    SPLITS_FILE,
    BorisAnnotations,
    SourceConfig,
    SplitAssignment,
    SplitConfig,
    SplitName,
    SplitTable,
    VideoInfo,
)

_DATE_IN_NAME = re.compile(r"_(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})_")


def recording_date(file_name: str) -> date | None:
    """Recording date from a file name like 'X_01.02.21_Cam.mp4' (day.month.year)."""
    match = _DATE_IN_NAME.search(file_name)
    if match is None:
        return None
    day, month, year = (int(g) for g in match.groups())
    if year < 100:
        year += 2000
    try:
        return date(year, month, day)
    except ValueError:
        return None


def session_of(video: VideoInfo, media_files: Sequence[str]) -> str | None:
    """'<subject>_<YYYY-MM-DD>', or None if no media file name carries a date."""
    for name in media_files:
        day = recording_date(name)
        if day is not None:
            return f"{video.subject}_{day.isoformat()}"
    return None


def hash_unit(key: str, salt: str) -> float:
    """Deterministic pseudo-random number in [0, 1) for a key."""
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:16], 16) / 16**16


def _closer(current: float, weight: float, target: float) -> bool:
    """Would adding `weight` bring `current` closer to `target`?"""
    return abs(current + weight - target) < abs(current - target)


def split_sessions(
    session_weights: Mapping[str, float], config: SplitConfig
) -> dict[str, SplitName]:
    """Deal one subject's sessions into splits, balancing the summed weights."""
    order = sorted(session_weights, key=lambda s: hash_unit(s, config.salt))
    total = sum(session_weights.values())
    target = {"test": config.test_fraction * total, "val": config.val_fraction * total}
    filled = {"test": 0.0, "val": 0.0}
    guarantee = len(order) >= 3
    result: dict[str, SplitName] = {}
    for position, session in enumerate(order):
        weight = session_weights[session]
        if position == len(order) - 1 and "train" not in result.values():
            result[session] = "train"  # training data always comes first
            break
        for split in ("test", "val"):
            empty = filled[split] == 0 and not any(v == split for v in result.values())
            if (guarantee and empty) or _closer(filled[split], weight, target[split]):
                result[session] = split
                filled[split] += weight
                break
        else:
            result[session] = "train"
    return result


def assign_splits(
    videos: Iterable[VideoInfo],
    media_map: dict[str, list[str]],
    blink_counts: Mapping[str, int] | None = None,
    config: SplitConfig | None = None,
) -> SplitTable:
    """Assign every observation to a split via its recording session.

    blink_counts (video id → number of blinks) is what gets balanced; sessions
    without blinks count as a tiny weight so they are still spread. Without
    blink_counts, clips are balanced instead.

    Observations without a dated media file form their own one-clip session
    (and are listed in `undated`), so they can't leak into another split.
    """
    config = config or SplitConfig()
    videos = sorted(videos, key=lambda v: v.video_id)
    session_by_video: dict[str, str] = {}
    undated: list[str] = []
    for video in videos:
        session = session_of(video, media_map.get(video.video_id, []))
        if session is None:
            undated.append(video.video_id)
            session = video.video_id
        session_by_video[video.video_id] = session

    weights: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for video in videos:
        clip_weight = 1.0 if blink_counts is None else blink_counts.get(video.video_id, 0) + 0.01
        weights[video.subject][session_by_video[video.video_id]] += clip_weight

    split_of_session: dict[str, SplitName] = {}
    for subject_sessions in weights.values():
        split_of_session.update(split_sessions(subject_sessions, config))

    assignments = [
        SplitAssignment(
            video_id=video.video_id,
            subject=video.subject,
            session=session_by_video[video.video_id],
            split=split_of_session[session_by_video[video.video_id]],
        )
        for video in videos
    ]
    return SplitTable(
        salt=config.salt,
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        assignments=tuple(assignments),
        undated=tuple(undated),
    )


def changed_assignments(old: SplitTable, new: SplitTable) -> list[str]:
    """Video ids that exist in both tables but moved (or vanished). Empty = append-only."""
    new_by_id = {a.video_id: a for a in new.assignments}
    changed = []
    for a in old.assignments:
        b = new_by_id.get(a.video_id)
        if b is None or b.split != a.split or b.session != a.session:
            changed.append(a.video_id)
    if (old.salt, old.val_fraction, old.test_fraction) != (new.salt, new.val_fraction, new.test_fraction):
        changed.append("<config: salt/fractions changed>")
    return changed


def load_split(path: Path = SPLITS_FILE) -> SplitTable:
    return SplitTable.model_validate_json(Path(path).read_text(encoding="utf-8"))


def write_split(table: SplitTable, path: Path = SPLITS_FILE, force: bool = False) -> str:
    """Write the split with overwrite protection. Returns what happened.

    'created' (new file), 'unchanged', 'extended' (only new observations
    added). Raises if existing assignments would change, unless force=True.
    """
    path = Path(path)
    status = "created"
    if path.exists():
        old = load_split(path)
        if old == table:
            return "unchanged"
        changed = changed_assignments(old, table)
        if changed and not force:
            raise RuntimeError(
                f"{len(changed)} existing assignments would change (e.g. {changed[:3]}). "
                "That would leak the locked test set. Use --force only if this is intended."
            )
        status = "overwritten" if changed else "extended"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(table.model_dump_json(indent=2), encoding="utf-8")
    return status


def summarise(table: SplitTable, annotations: BorisAnnotations) -> str:
    """Sessions / clips / blinks per subject and split, plus warnings."""
    blinks = Counter(e.video_id for e in annotations.events if e.event_type == "blink")
    rows: dict[tuple[str, str], dict[str, set | int]] = defaultdict(
        lambda: {"sessions": set(), "clips": 0, "blinks": 0}
    )
    for a in table.assignments:
        for key in ((a.subject, a.split), ("ALL", a.split)):
            rows[key]["sessions"].add(a.session)
            rows[key]["clips"] += 1
            rows[key]["blinks"] += blinks[a.video_id]

    splits: tuple[SplitName, ...] = ("train", "val", "test")
    subjects = sorted({a.subject for a in table.assignments}) + ["ALL"]
    lines = [f"{'subject':10s}" + "".join(f"{s:>24s}" for s in splits),
             f"{'':10s}" + "".join(f"{'sess/clips/blinks':>24s}" for _ in splits)]
    warnings = []
    for subject in subjects:
        cells = []
        for split in splits:
            r = rows.get((subject, split))
            if r is None:
                cells.append(f"{'-':>24s}")
                if subject != "ALL" and split != "train":
                    warnings.append(f"{subject} has no session in {split}")
            else:
                cells.append(f"{len(r['sessions']):>10d} /{r['clips']:>5d} /{r['blinks']:>5d}")
        lines.append(f"{subject:10s}" + "".join(cells))
    if table.undated:
        warnings.append(f"{len(table.undated)} observations without a date (own session each)")
    lines += [f"WARNING: {w}" for w in warnings]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    source = SourceConfig()
    parser = argparse.ArgumentParser(description="Session-level train/val/test split.")
    parser.add_argument("export", nargs="?", type=Path, default=source.annotation_file)
    parser.add_argument("--project", type=Path, default=source.boris_project)
    parser.add_argument("--out", type=Path, default=SPLITS_FILE)
    parser.add_argument("--force", action="store_true", help="allow changing existing assignments")
    args = parser.parse_args(argv)
    if args.export is None or args.project is None:
        sys.exit("need the export and the .boris project (args or BLINK_ANNOTATION_FILE / BLINK_BORIS_PROJECT)")

    annotations = load_boris_export(args.export)
    blinks = Counter(e.video_id for e in annotations.events if e.event_type == "blink")
    table = assign_splits(annotations.videos, load_media_map(args.project), blinks)
    status = write_split(table, args.out, force=args.force)
    print(f"{args.out}: {status}\n")
    print(summarise(table, annotations))


if __name__ == "__main__":
    main()
