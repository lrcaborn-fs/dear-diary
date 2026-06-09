#!/usr/bin/env python3
"""
extract.py — Extract Claude Code conversation transcripts from ~/.claude/projects/
for a given date and write one structured JSON file per day to ./output/.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Set


def resolve_date(date_str: Optional[str]) -> date:
    """Return the target date. Defaults to yesterday in host local TZ."""
    if date_str:
        return date.fromisoformat(date_str)
    local_now = datetime.now().astimezone()
    return (local_now - timedelta(days=1)).date()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract Claude Code conversation transcripts for a given date."
    )

    date_group = parser.add_mutually_exclusive_group()
    date_group.add_argument(
        "--date",
        metavar="YYYY-MM-DD",
        help="Single date to extract (default: yesterday)",
    )
    date_group.add_argument(
        "--from",
        dest="from_date",
        metavar="YYYY-MM-DD",
        help="Start date of range (inclusive)",
    )

    parser.add_argument(
        "--to",
        metavar="YYYY-MM-DD",
        dest="to_date",
        help="End date of range (inclusive, requires --from)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats to stderr without writing files",
    )
    parser.add_argument(
        "--output-dir",
        default="./output",
        metavar="DIR",
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        metavar="DIR",
        help="Claude storage directory (default: ~/.claude)",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Configuration file (default: config.json next to this script)",
    )

    args = parser.parse_args(argv)

    if args.to_date and not args.from_date:
        parser.error("--to requires --from")

    return args


def get_target_dates(args) -> List[date]:
    """Return the list of dates to process based on parsed args."""
    if args.from_date:
        start = date.fromisoformat(args.from_date)
        end = date.fromisoformat(args.to_date) if args.to_date else start
        if end < start:
            print("ERROR: --to date must be >= --from date", file=sys.stderr)
            sys.exit(1)
        result = []
        current = start
        while current <= end:
            result.append(current)
            current += timedelta(days=1)
        return result
    else:
        return [resolve_date(args.date)]


_DEFAULT_CONFIG = {"git_commits": {"enabled": False, "additional_repos": []}}


def load_config(config_path: Optional[str]) -> dict:
    """Load config from JSON file. Returns defaults if file is missing or malformed."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return _DEFAULT_CONFIG.copy()
    except (json.JSONDecodeError, OSError) as e:
        print(f"WARNING: could not load config {config_path}: {e}", file=sys.stderr)
        return _DEFAULT_CONFIG.copy()


_git_root_cache: dict = {}


def _git_repo_root(path: str) -> Optional[str]:
    """Return the git repo root for the given path, or None if not in a git repo."""
    if path in _git_root_cache:
        return _git_root_cache[path]
    try:
        result = subprocess.run(
            ["git", "-C", path, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=10,
        )
        root = result.stdout.strip() if result.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        root = None
    _git_root_cache[path] = root
    return root


def _collect_cwds(matched_sessions: List[dict]) -> Set[str]:
    """Return unique cwd values found in the matched session files.

    Collects the top 3 most frequent cwds per session to capture
    significant working directories while filtering random directory jumps.
    """
    cwds: Set[str] = set()
    for session_meta in matched_sessions:
        cwd_counts: Dict[str, int] = {}
        try:
            with open(session_meta["file_path"], "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    cwd = msg.get("cwd")
                    if cwd:
                        cwd_counts[cwd] = cwd_counts.get(cwd, 0) + 1
        except (OSError, PermissionError):
            pass
        top_cwds = sorted(cwd_counts, key=cwd_counts.get, reverse=True)[:3]
        cwds.update(top_cwds)
    return cwds


def discover_repo_paths(matched_sessions: List[dict], additional_repos: List[str]) -> List[str]:
    """Return deduplicated git repo root paths from session cwds and additional_repos config."""
    candidates = list(_collect_cwds(matched_sessions)) + list(additional_repos)
    roots: Set[str] = set()
    for path in candidates:
        if _is_temp_path(path):
            continue
        if not os.path.isdir(path):
            print(f"WARNING: skipping non-existent path: {path}", file=sys.stderr)
            continue
        root = _git_repo_root(path)
        if root:
            roots.add(root)
        else:
            print(f"WARNING: not a git repository, skipping: {path}", file=sys.stderr)
    return sorted(roots)


def collect_git_commits(repo_paths: List[str], target_date: date, local_tz) -> List[dict]:
    """Collect commits from the given repos whose author date falls on target_date (local TZ).

    Returns flat list of {repo, hash, timestamp, branch, message}.
    Deduplicates by hash across repos.
    """
    # Day boundaries in local timezone, formatted for git
    day_start = datetime(target_date.year, target_date.month, target_date.day,
                         0, 0, 0, tzinfo=local_tz)
    day_end = day_start + timedelta(days=1)
    start_str = day_start.isoformat()
    end_str = day_end.isoformat()

    seen_hashes: Set[str] = set()
    all_commits: List[dict] = []

    for repo in repo_paths:
        try:
            result = subprocess.run(
                [
                    "git", "-C", repo, "log", "--all",
                    f"--after={start_str}", f"--before={end_str}",
                    "--format=%H%x00%aI%x00%D%x00%s",
                    "--max-count=200",
                ],
                capture_output=True, text=True, timeout=30,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            print(f"WARNING: git log failed for {repo}: {e}", file=sys.stderr)
            continue

        if result.returncode != 0:
            print(f"WARNING: git log error for {repo}: {result.stderr.strip()}", file=sys.stderr)
            continue

        for raw_line in result.stdout.splitlines():
            parts = raw_line.split("\x00", 3)
            if len(parts) != 4:
                continue
            commit_hash, author_date_str, decorations, message = parts

            # Filter precisely by author date in local TZ
            try:
                author_dt = datetime.fromisoformat(author_date_str.replace("Z", "+00:00"))
                if author_dt.astimezone(local_tz).date() != target_date:
                    continue
            except ValueError:
                continue

            if commit_hash in seen_hashes:
                continue
            seen_hashes.add(commit_hash)

            # Parse branch from decorations (e.g. "HEAD -> main, origin/main")
            branch = ""
            if decorations:
                for part in decorations.split(","):
                    part = part.strip()
                    if part.startswith("HEAD -> "):
                        branch = part[len("HEAD -> "):]
                        break
                    if part and not part.startswith("tag:"):
                        branch = part

            all_commits.append({
                "repo": repo,
                "hash": commit_hash,
                "timestamp": author_date_str,
                "branch": branch,
                "message": message,
            })

    return all_commits


def _group_commits_by_repo(commits: List[dict]) -> List[dict]:
    """Group flat commit list into per-repo structure."""
    repo_map: Dict[str, List[dict]] = {}
    for c in commits:
        repo_map.setdefault(c["repo"], []).append({
            "hash": c["hash"],
            "timestamp": c["timestamp"],
            "branch": c["branch"],
            "message": c["message"],
        })
    return [
        {"repo": repo, "commit_count": len(cs), "commits": cs}
        for repo, cs in sorted(repo_map.items())
    ]


def discover_sessions(source_dir: str) -> List[dict]:
    """Scan source_dir/projects/*/*.jsonl and return session metadata dicts.

    Each entry: {file_path, session_id, project_dir}
    """
    projects_dir = os.path.join(source_dir, "projects")
    sessions = []
    try:
        project_entries = os.scandir(projects_dir)
    except FileNotFoundError:
        print(f"ERROR: source directory not found: {projects_dir}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"ERROR: permission denied accessing {projects_dir}: {e}", file=sys.stderr)
        sys.exit(1)

    for project_entry in project_entries:
        if not project_entry.is_dir():
            continue
        try:
            for file_entry in os.scandir(project_entry.path):
                if file_entry.is_file() and file_entry.name.endswith(".jsonl"):
                    session_id = file_entry.name[:-6]  # strip .jsonl
                    sessions.append({
                        "file_path": file_entry.path,
                        "session_id": session_id,
                        "project_dir": project_entry.name,
                    })
        except PermissionError as e:
            print(f"WARNING: permission denied scanning {project_entry.path}: {e}", file=sys.stderr)

    return sessions


def _session_has_activity_on_date(file_path: str, target_date: date, local_tz) -> bool:
    """Return True if the session file has any message timestamped on target_date (local TZ)."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts_str = msg.get("timestamp")
                if ts_str:
                    try:
                        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                        if ts.astimezone(local_tz).date() == target_date:
                            return True
                    except ValueError:
                        pass
    except (OSError, PermissionError):
        pass
    return False


def _message_is_on_date(msg: dict, target_date: date, local_tz) -> bool:
    """Return True if msg's timestamp falls on target_date in local_tz, or if no timestamp."""
    ts_str = msg.get("timestamp")
    if not ts_str:
        return True
    try:
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return ts.astimezone(local_tz).date() == target_date
    except ValueError:
        return True


def filter_sessions_by_date(
    sessions: List[dict], target_date: date, local_tz
) -> List[dict]:
    """Return sessions that have at least one message on target_date (local TZ).

    A multi-day session is matched for every date on which it has activity,
    so its messages appear in the correct per-date diary rather than only
    in the diary for the session's final day.
    """
    return [
        session for session in sessions
        if _session_has_activity_on_date(session["file_path"], target_date, local_tz)
    ]


import tempfile as _tempfile

_TEMP_PREFIXES = tuple({
    _tempfile.gettempdir(),
    "/tmp",
    "/private/tmp",
    "/var/folders",
    "/private/var/folders",
})


def _is_temp_path(path: str) -> bool:
    """Return True if the path is under a known temp directory."""
    return path.startswith(_TEMP_PREFIXES)


def _is_subprocess_session(file_path: str) -> bool:
    """Return True if the session is an automated subprocess (has queue-operation messages).

    Subprocess/subagent sessions start with queue-operation entries before any
    user or assistant messages. Human-initiated sessions never contain these.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg_type = msg.get("type")
                if msg_type == "queue-operation":
                    return True
                if msg_type not in ("queue-operation", "file-history-snapshot"):
                    return False
    except (OSError, PermissionError):
        pass
    return False


_SKIP_TYPES = frozenset({
    "tool_use", "tool_result", "thinking",
    "file-history-snapshot", "progress", "last-prompt",
})


def _extract_text_blocks(content) -> Optional[str]:
    """Extract and join text from content (str or list of blocks). Returns None if no text."""
    if isinstance(content, str):
        text = content.strip()
        return text if text else None
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def extract_messages(session_file: str):
    """Parse JSONL line-by-line, yielding {role, text, timestamp, cwd, git_branch}.

    Skips:
    - Messages where isMeta is truthy
    - Messages whose type is not 'user' or 'assistant'
    - Content blocks of type tool_use, tool_result, thinking, file-history-snapshot,
      progress, last-prompt
    - Messages with no text content after filtering
    - Malformed JSON lines (warns to stderr)
    """
    try:
        f = open(session_file, "r", encoding="utf-8")
    except (OSError, PermissionError) as e:
        print(f"WARNING: cannot open {session_file}: {e}", file=sys.stderr)
        return

    with f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                print(
                    f"WARNING: malformed JSON in {session_file}:{lineno}: {e}",
                    file=sys.stderr,
                )
                continue

            if msg.get("isMeta"):
                continue

            message_body = msg.get("message")
            if not isinstance(message_body, dict):
                continue

            role = message_body.get("role")
            if role not in ("user", "assistant"):
                continue

            content = message_body.get("content")
            text = _extract_text_blocks(content)
            if text is None:
                continue

            yield {
                "role": role,
                "text": text,
                "timestamp": msg.get("timestamp"),
                "cwd": msg.get("cwd"),
                "git_branch": msg.get("gitBranch"),
            }


def assemble_output(target_date: date, matched_sessions: List[dict], local_tz) -> dict:
    """Extract messages from matched sessions and assemble the output JSON structure.

    Only messages whose timestamps fall on target_date (local TZ) are included,
    so multi-day sessions contribute only the work from that specific date.
    The session summary uses the overall first user message to preserve session
    identity across context compactions and date boundaries.

    Groups sessions by project (using cwd from target-date messages). Each session
    includes session_id, time_range, git_branch, summary, and messages array.
    """
    now = datetime.now().astimezone()

    # project_path -> list of session dicts
    projects_map: Dict[str, List[dict]] = {}

    total_sessions = 0
    total_messages = 0
    subprocess_sessions = 0

    for session_meta in matched_sessions:
        all_messages = list(extract_messages(session_meta["file_path"]))
        if not all_messages:
            continue

        if _is_subprocess_session(session_meta["file_path"]):
            subprocess_sessions += 1
            continue

        # Filter to messages on target_date
        messages = [m for m in all_messages if _message_is_on_date(m, target_date, local_tz)]
        if not messages:
            continue

        msg_count = len(messages)

        # Derive project path from most frequent cwd in target-date messages
        cwd_counts: Dict[str, int] = {}
        for m in messages:
            c = m.get("cwd")
            if c:
                cwd_counts[c] = cwd_counts.get(c, 0) + 1
        project_key = max(cwd_counts, key=cwd_counts.get) if cwd_counts else session_meta["project_dir"]

        if _is_temp_path(project_key):
            continue

        # Time range: first and last timestamps among target-date messages
        timestamps = [m["timestamp"] for m in messages if m.get("timestamp")]
        time_start = timestamps[0] if timestamps else None
        time_end = timestamps[-1] if timestamps else None

        # Git branch: first target-date message that has one
        git_branch = None
        for m in messages:
            if m.get("git_branch"):
                git_branch = m["git_branch"]
                break

        # Summary: first user message from the full session, so session identity is
        # preserved even when today's first message is a context-compaction summary
        summary = None
        for m in all_messages:
            if m["role"] == "user":
                summary = m["text"][:200]
                break

        session_out = {
            "session_id": session_meta["session_id"],
            "time_range": {"start": time_start, "end": time_end},
            "git_branch": git_branch,
            "summary": summary,
            "messages": [
                {"role": m["role"], "text": m["text"], "timestamp": m["timestamp"]}
                for m in messages
            ],
        }

        projects_map.setdefault(project_key, []).append(session_out)
        total_sessions += 1
        total_messages += msg_count

    projects_list = [
        {"project": proj, "sessions": sessions}
        for proj, sessions in sorted(projects_map.items())
    ]

    return {
        "date": target_date.isoformat(),
        "extracted_at": now.isoformat(),
        "stats": {
            "session_count": total_sessions,
            "subprocess_session_count": subprocess_sessions,
            "project_count": len(projects_map),
            "message_count": total_messages,
        },
        "projects": projects_list,
    }


def write_output(data: dict, output_dir: str, target_date: date) -> str:
    """Write output JSON to output_dir/YYYY-MM-DD.json. Returns the file path."""
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{target_date.isoformat()}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        output = json.dumps(data, indent=2, ensure_ascii=False)
        # Escape U+2028/U+2029 — literal LS/PS in JSON strings confuse editors
        output = output.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        f.write(output)
        f.write("\n")
    return out_path


def main(argv=None):
    args = parse_args(argv)
    dates = get_target_dates(args)
    source_dir = args.source_dir or os.path.expanduser("~/.claude")
    local_tz = datetime.now().astimezone().tzinfo

    config = load_config(args.config)
    git_cfg = config.get("git_commits", {})
    git_enabled = git_cfg.get("enabled", False)

    all_sessions = discover_sessions(source_dir)

    for d in dates:
        print(f"Extracting for: {d}", file=sys.stderr)
        matched = filter_sessions_by_date(all_sessions, d, local_tz)
        print(f"  {len(matched)} session(s) matched for {d}", file=sys.stderr)
        data = assemble_output(d, matched, local_tz)

        if git_enabled:
            repos = discover_repo_paths(matched, git_cfg.get("additional_repos", []))
            commits = collect_git_commits(repos, d, local_tz)
            data["commits"] = _group_commits_by_repo(commits)
        else:
            data["commits"] = []

        stats = data["stats"]
        print(
            f"  projects={stats['project_count']}, sessions={stats['session_count']}, "
            f"messages={stats['message_count']}",
            file=sys.stderr,
        )
        if not args.dry_run:
            out_path = write_output(data, args.output_dir, d)
            print(f"Written: {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
