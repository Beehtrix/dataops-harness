from __future__ import annotations

import json
import os
import posixpath
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.core.context import Message, RunState, RunStatus, ToolCall, ToolResult
from src.core.policy import LimitsPolicy, PoliciesConfig, load_policies
from src.hooks.anti_thrash import invalidate_folded_signatures, pair_tool_calls_with_results
from src.hooks.base import PostToolDecision, PostToolUseHook

FOLDED_MARKER = "[Compacted "
_SMALL_PIN_MAX_CHARS = 600
_APPLIED_PATCH_PREFIX = "Applied patch to:"
_UNPINNABLE_READ_PREFIXES = (
    FOLDED_MARKER,
    "[Output spilled:",
    "Tool execution interrupted before checkpoint completion.",
    "Unknown tool:",
    "Invalid ",
    "Path escapes",
)
_UNPINNABLE_READ_PREFIX_RE = re.compile(
    r"^(?:"
    r"[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception):"
    r"|(?i:error)\s*:"
    r"|(?:BLOCKED by hook|Permission denied|File not found|Tool skipped|Path escapes|Invalid\b)\s*:"
    r")"
)
_ERROR_LINE_RE = re.compile(
    r"(?:\b(?:ERROR|FATAL|CRITICAL|FAIL(?:ED)?|Traceback|Exception|OutOfMemoryError|AssertionError)\b|\bCaused by:)",
    re.IGNORECASE,
)


def _sanitize_segment(raw: str, fallback: str) -> str:
    """Sanitize a path segment against traversal, separators, and dot-only names."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).replace("..", "_").strip("._")
    return cleaned or fallback


def _parse_started_at(raw_value: Any) -> datetime | None:
    """Parse an ISO timestamp, epoch seconds, or datetime into UTC datetime."""
    if raw_value is None:
        return None
    if isinstance(raw_value, datetime):
        return raw_value.replace(tzinfo=UTC) if raw_value.tzinfo is None else raw_value.astimezone(UTC)
    if isinstance(raw_value, (int, float)):
        return datetime.fromtimestamp(float(raw_value), tz=UTC)
    if isinstance(raw_value, str) and raw_value.strip():
        parsed = datetime.fromisoformat(raw_value.strip())
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return None


def _truncate_lines_and_chars(
    lines: list[str],
    raw_text: str,
    *,
    from_tail: bool,
    max_lines: int,
    max_chars: int,
) -> str:
    """Extract a bounded head or tail excerpt respecting both line and char caps."""
    if not raw_text:
        return ""
    if len(lines) <= 1:
        return raw_text[-max_chars:] if from_tail else raw_text[:max_chars]
    selected = lines[-max_lines:] if from_tail else lines[:max_lines]
    joined = "\n".join(selected)
    if len(joined) <= max_chars:
        return joined
    return joined[-max_chars:] if from_tail else joined[:max_chars]


def _extract_middle_error_lines(
    lines: list[str],
    start: int,
    end: int,
    *,
    max_lines: int = 10,
    max_chars: int = 800,
) -> str:
    """Extract error/exception lines from the omitted middle region with line numbers."""
    if start >= end or max_lines <= 0 or max_chars <= 0:
        return ""
    matched: list[str] = []
    used_chars = 0
    for idx in range(start, end):
        stripped = lines[idx].strip()
        if not stripped or not _ERROR_LINE_RE.search(stripped):
            continue
        entry = f"L{idx + 1}: {stripped}"
        if len(entry) > 160:
            entry = f"{entry[:157]}..."
        sep = 1 if matched else 0
        if used_chars + sep + len(entry) > max_chars:
            if not matched:
                matched.append(entry[:max_chars])
            break
        matched.append(entry)
        used_chars += sep + len(entry)
        if len(matched) >= max_lines:
            break
    return "\n".join(matched)


def _clip_single_line(text: str, limit: int) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _json_preview(content: str) -> str:
    try:
        data = json.loads(content)
        if isinstance(data, dict) and ("sql" in data or "columns" in data):
            parts = []
            sql = data.get("sql")
            if isinstance(sql, str) and sql.strip():
                parts.append(f"sql={_clip_single_line(sql, 60)}")
            rows = data.get("rows")
            count = data.get("row_count")
            if isinstance(count, int) and not isinstance(count, bool):
                parts.append(f"rows={count}")
            elif isinstance(rows, list):
                parts.append(f"rows={len(rows)}")
            columns = data.get("columns")
            if isinstance(columns, list) and columns:
                parts.append("cols=" + ",".join(map(str, columns[:5])))
            if isinstance(rows, list) and rows:
                sample = json.dumps(rows[0], ensure_ascii=False, separators=(",", ":"))
                parts.append(f"sample={_clip_single_line(sample, 40)}")
            if parts:
                return _clip_single_line("; ".join(parts), 140)

        if isinstance(data, dict) and "root" in data:
            parts = [f"root={data['root']}"]
            if data.get("direction"):
                parts.append(f"dir={data['direction']}")
            nodes = data.get("nodes")
            if isinstance(nodes, dict):
                parts.append(f"nodes={len(nodes)}")
            edges = data.get("edges")
            if isinstance(edges, list):
                parts.append(f"edges={len(edges)}")
            if isinstance(nodes, dict) and nodes:
                parts.append(",".join(list(nodes)[:5]))
            return _clip_single_line("; ".join(parts), 140)

        compact = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return _clip_single_line(compact, 100)
    except (ValueError, RecursionError):
        return _clip_single_line(content, 80)


def _fold_tool_message(msg: Message) -> str:
    """Produce a concise deterministic one-line summary for an older tool message."""
    tool_label = msg.tool_name or "tool"
    content = msg.content
    if content.startswith("[Output spilled:"):
        first_line = content.splitlines()[0].strip()
        return f"{FOLDED_MARKER}{tool_label}] {first_line}"

    lines = content.splitlines()
    if tool_label in {"run_sql_readonly", "query_lineage"} and content.lstrip().startswith(
        ("{", "[")
    ):
        preview = _json_preview(content)
    else:
        first_non_empty = next((ln.strip() for ln in lines if ln.strip()), "(empty)")
        preview = _clip_single_line(first_non_empty, 80)
    return f"{FOLDED_MARKER}{tool_label} | {len(lines)}L, {len(content)}C] {preview}"


def _is_scratch_path(raw_path: str, workspace_root: Path | None = None) -> bool:
    cleaned = raw_path.strip()
    if not cleaned:
        return False
    if workspace_root is not None:
        scratch_root = (workspace_root / ".scratch").resolve()
        return (workspace_root / cleaned).resolve().is_relative_to(scratch_root)
    norm = (
        posixpath.normpath(cleaned)
        if os.sep == "/"
        else posixpath.normpath(cleaned.replace("\\", "/"))
    )
    return norm == ".scratch" or norm.startswith(".scratch/")


def _is_incident_artifact_path(norm_path: str) -> bool:
    return norm_path == "incidents" or norm_path.startswith("incidents/")


def _is_unpinnable_read_output(content: str) -> bool:
    return content.startswith(_UNPINNABLE_READ_PREFIXES) or bool(
        _UNPINNABLE_READ_PREFIX_RE.match(content)
    )


def _normalize_pinned_path(raw_path: str, workspace_root: Path | None = None) -> str:
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    if workspace_root is not None:
        root = workspace_root.resolve()
        resolved = (root / cleaned).resolve()
        if not resolved.is_relative_to(root):
            return ""
        rel = resolved.relative_to(root).as_posix()
        return "" if rel in ("", ".") else rel
    norm = (
        posixpath.normpath(cleaned)
        if os.sep == "/"
        else posixpath.normpath(cleaned.replace("\\", "/"))
    )
    return "" if norm in ("", ".") else norm


def _extract_read_file_path(messages: list[Message], tool_msg_idx: int) -> str | None:
    if tool_msg_idx < 0 or tool_msg_idx >= len(messages):
        return None
    msg = messages[tool_msg_idx]
    if msg.role != "tool" or msg.tool_name != "read_file":
        return None

    run_start = tool_msg_idx
    while run_start > 0 and messages[run_start - 1].role == "tool":
        run_start -= 1
    if run_start == 0 or messages[run_start - 1].role != "assistant":
        return None
    asst_idx = run_start - 1
    run_end = tool_msg_idx + 1
    while run_end < len(messages) and messages[run_end].role == "tool":
        run_end += 1

    for call, rel_idx, _ in pair_tool_calls_with_results(messages[asst_idx:run_end]):
        if rel_idx is not None and asst_idx + rel_idx == tool_msg_idx:
            if call.name != "read_file":
                return None
            raw_path = call.arguments.get("path")
            return raw_path if isinstance(raw_path, str) and raw_path.strip() else None
    return None


def _extract_applied_patch_paths(content: str) -> list[str]:
    if not content:
        return []
    first_line = content.splitlines()[0]
    if not first_line.startswith(_APPLIED_PATCH_PREFIX):
        return []
    payload = first_line[len(_APPLIED_PATCH_PREFIX) :].removeprefix(" ")
    paths: list[str] = []
    for entry in payload.split(", "):
        if not entry:
            continue
        cleaned = entry.replace("\\", "/") if os.name == "nt" else entry
        norm = posixpath.normpath(cleaned)
        if norm and norm != "." and norm not in paths:
            paths.append(norm)
    return paths


def _select_pinned_read_indices(
    messages: list[Message],
    prefix_end: int,
    recent_start: int,
    *,
    max_files: int,
    max_chars: int,
    max_total_chars: int,
    workspace_root: Path | None = None,
    patched_before: Mapping[str, int] | None = None,
    pending_chars: int = 0,
) -> set[int]:
    if max_files <= 0 or max_chars <= 0 or max_total_chars <= 0:
        return set()
    projected_base_chars = max(pending_chars, 0)
    for idx, msg in enumerate(messages):
        if (
            prefix_end <= idx < recent_start
            and msg.role == "tool"
            and not msg.content.startswith(FOLDED_MARKER)
        ):
            projected_base_chars += len(_fold_tool_message(msg))
        else:
            projected_base_chars += len(msg.content)
    def _candidate_read_path(idx: int) -> str | None:
        msg = messages[idx]
        if msg.role != "tool" or msg.tool_name != "read_file" or not msg.content.strip():
            return None
        if _is_unpinnable_read_output(msg.content):
            return None
        raw_path = _extract_read_file_path(messages, idx)
        if not raw_path or _is_scratch_path(raw_path, workspace_root):
            return None
        return _normalize_pinned_path(raw_path, workspace_root) or None

    last_patch_idx: dict[str, int] = {}
    legacy_end = min(min(patched_before.values()), len(messages)) if patched_before else len(messages)
    for idx in range(prefix_end, legacy_end):
            msg = messages[idx]
            if msg.role == "tool" and msg.tool_name == "apply_patch":
                for patched_path in _extract_applied_patch_paths(msg.content):
                    norm_patched = _normalize_pinned_path(patched_path, workspace_root)
                    if norm_patched:
                        last_patch_idx[norm_patched] = idx

    seen_paths: set[str] = set()
    for idx in range(recent_start, len(messages)):
        norm_path = _candidate_read_path(idx)
        if norm_path:
            seen_paths.add(norm_path)

    primary: list[tuple[int, int, int]] = []
    incidents: list[tuple[int, int, int]] = []
    for idx in range(recent_start - 1, prefix_end - 1, -1):
        norm_path = _candidate_read_path(idx)
        if not norm_path:
            continue
        if patched_before and idx < patched_before.get(norm_path, -1):
            continue
        if last_patch_idx.get(norm_path, -1) > idx:
            continue
        if norm_path in seen_paths:
            continue
        seen_paths.add(norm_path)
        msg_len = len(messages[idx].content)
        delta = msg_len - len(_fold_tool_message(messages[idx]))
        entry = (idx, msg_len, delta)
        if _is_incident_artifact_path(norm_path):
            incidents.append(entry)
        else:
            primary.append(entry)

    selected: list[tuple[int, int, int]] = []
    selected_ids: set[int] = set()
    used_chars = 0
    projected_total = projected_base_chars

    def _try_pin(idx: int, msg_len: int, delta: int) -> bool:
        nonlocal used_chars, projected_total
        if used_chars + msg_len > max_chars:
            return False
        selected.append((idx, msg_len, delta))
        selected_ids.add(idx)
        used_chars += msg_len
        projected_total += delta
        return True

    primary_negative = [entry for entry in primary if entry[2] < 0]
    primary_zero = [entry for entry in primary if entry[2] == 0]
    primary_positive = [entry for entry in primary if entry[2] > 0]
    incident_negative = [entry for entry in incidents if entry[2] < 0]
    incident_non_negative = [entry for entry in incidents if entry[2] >= 0]

    for idx, msg_len, delta in primary_negative:
        _try_pin(idx, msg_len, delta)

    primary_slots = 0
    overflow_small: list[tuple[int, int, int]] = []
    for idx, msg_len, delta in primary_positive:
        if primary_slots < max_files and _try_pin(idx, msg_len, delta):
            primary_slots += 1
        elif msg_len <= _SMALL_PIN_MAX_CHARS:
            overflow_small.append((idx, msg_len, delta))

    for idx, msg_len, delta in overflow_small:
        _try_pin(idx, msg_len, delta)

    for idx, msg_len, delta in incident_negative:
        _try_pin(idx, msg_len, delta)

    for idx, msg_len, delta in primary_zero:
        _try_pin(idx, msg_len, delta)

    inc_slots = max(max_files - len(selected), 0)
    for idx, msg_len, delta in incident_non_negative:
        if inc_slots <= 0:
            break
        if _try_pin(idx, msg_len, delta):
            inc_slots -= 1

    if projected_total > max_total_chars:
        kept_non_zero: list[tuple[int, int, int]] = []
        for entry in selected:
            if entry[2] == 0:
                selected_ids.discard(entry[0])
                used_chars -= entry[1]
            else:
                kept_non_zero.append(entry)
        selected = kept_non_zero

        unselected_negative = [
            entry
            for entry in (*primary_negative, *incident_negative)
            if entry[0] not in selected_ids
        ]

        def _backfill_negative() -> None:
            for idx, msg_len, delta in unselected_negative:
                if idx not in selected_ids:
                    _try_pin(idx, msg_len, delta)

        _backfill_negative()
        evict_pos = len(selected) - 1
        while evict_pos >= 0 and projected_total > max_total_chars:
            evict_idx, evict_len, evict_delta = selected[evict_pos]
            if evict_delta > 0:
                selected.pop(evict_pos)
                selected_ids.discard(evict_idx)
                used_chars -= evict_len
                projected_total -= evict_delta
                _backfill_negative()
            evict_pos -= 1

        if projected_total > max_total_chars and len(unselected_negative) > 1:
            # Keep the surviving original pins. A large backfilled read can
            # crowd out a smaller one that saves more context within its tier.
            backfill_ids = {idx for idx, _, _ in unselected_negative}
            selected = [entry for entry in selected if entry[0] not in backfill_ids]
            selected_ids.difference_update(backfill_ids)
            used_chars = sum(msg_len for _, msg_len, _ in selected)
            projected_total = projected_base_chars + sum(delta for _, _, delta in selected)

            primary_negative_ids = {idx for idx, _, _ in primary_negative}
            for entry in sorted(
                unselected_negative,
                key=lambda entry: (entry[0] not in primary_negative_ids, entry[2]),
            ):
                _try_pin(*entry)

        if projected_total > max_total_chars:
            return set()

        for idx, msg_len, delta in primary_zero:
            _try_pin(idx, msg_len, delta)

        inc_slots = max(max_files - len(selected), 0)
        for idx, msg_len, delta in incident_non_negative:
            if inc_slots <= 0:
                break
            if delta == 0 and _try_pin(idx, msg_len, delta):
                inc_slots -= 1

    return selected_ids


class ContextCompactorHook(PostToolUseHook):
    """Spills huge tool outputs, folds old tool history prefix-safely, and enforces budgets."""

    def __init__(
        self,
        workspace_root: Path | None = None,
        limits: LimitsPolicy | None = None,
        policies: PoliciesConfig | None = None,
        recent_turns_to_keep: int = 2,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if limits is not None:
            self.limits = limits
        elif policies is not None:
            self.limits = policies.limits
        else:
            self.limits = load_policies().limits

        self.workspace_root = (workspace_root or Path("workspace")).resolve()
        self.recent_turns_to_keep = max(recent_turns_to_keep, 1)
        self._now_fn = now_fn or (lambda: datetime.now(UTC))

    def _current_utc(self) -> datetime:
        now = self._now_fn()
        return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)

    def _ensure_started_at(self, state: RunState, now: datetime) -> datetime:
        raw = getattr(state, "started_at", None)
        if raw is None:
            raw = state.metadata.get("started_at")
        parsed = _parse_started_at(raw)
        if parsed is not None:
            return parsed
        state.metadata["started_at"] = now.isoformat()
        return now

    def _spill_large_output(
        self, state: RunState, tool_call: ToolCall, result: ToolResult
    ) -> str | None:
        lines = result.output.splitlines()
        line_count = len(lines)
        char_count = len(result.output)
        if (
            line_count <= self.limits.compactor_max_lines
            and char_count <= self.limits.compactor_max_chars
        ):
            return None

        scratch_root = (self.workspace_root / ".scratch").resolve()
        if tool_call.name == "read_file" and not result.is_error:
            path = str(tool_call.arguments.get("path") or "").strip()
            if _is_scratch_path(path, self.workspace_root):
                return None

        safe_run_id = _sanitize_segment(state.run_id, "run")
        safe_call_id = _sanitize_segment(tool_call.id, "call")
        spill_path = (scratch_root / safe_run_id / f"{safe_call_id}.txt").resolve()
        if not spill_path.is_relative_to(scratch_root):
            raise ValueError(f"Spill path escaped .scratch/: {spill_path}")

        spill_path.parent.mkdir(parents=True, exist_ok=True)
        spill_path.write_text(result.output, encoding="utf-8")
        rel_path = spill_path.relative_to(self.workspace_root).as_posix()

        compaction_meta = state.metadata.setdefault("compaction", {})
        compaction_meta["spilled_outputs"] = int(compaction_meta.get("spilled_outputs", 0)) + 1
        spilled_files = state.metadata.setdefault("spilled_files", [])
        if rel_path not in spilled_files:
            spilled_files.append(rel_path)

        return self._format_spill_summary(
            lines=lines,
            raw_output=result.output,
            line_count=line_count,
            char_count=char_count,
            rel_path=rel_path,
        )

    def _format_spill_summary(
        self,
        *,
        lines: list[str],
        raw_output: str,
        line_count: int,
        char_count: int,
        rel_path: str,
    ) -> str:
        body_budget = max(self.limits.compactor_max_chars - 500, 200)
        line_cap = min(15, max(self.limits.compactor_max_lines // 4, 3))
        hint_end = min(100, max(self.limits.compactor_max_lines, 1))

        error_excerpt = ""
        if line_count > 2 * line_cap:
            error_budget = min(800, max(body_budget // 4, 150))
            error_excerpt = _extract_middle_error_lines(
                lines,
                line_cap,
                max(line_count - line_cap, line_cap),
                max_lines=10,
                max_chars=error_budget,
            )

        text_budget = (
            max(body_budget - len(error_excerpt) - 40, 120)
            if error_excerpt
            else body_budget
        )
        head_budget = text_budget // 2
        tail_budget = text_budget - head_budget

        head = _truncate_lines_and_chars(
            lines, raw_output, from_tail=False, max_lines=line_cap, max_chars=head_budget
        )
        tail = _truncate_lines_and_chars(
            lines, raw_output, from_tail=True, max_lines=line_cap, max_chars=tail_budget
        )
        omitted_lines = max(line_count - (2 * line_cap), 0)
        omitted_desc = (
            f"{omitted_lines} middle lines omitted"
            if line_count > 2 * line_cap
            else f"{max(char_count - len(head) - len(tail), 0)} middle chars omitted"
        )
        error_block = (
            f"--- KEY ERROR LINES ---\n{error_excerpt}\n" if error_excerpt else ""
        )
        return (
            f"[Output spilled: {line_count} lines, {char_count} chars -> {rel_path}]\n"
            f'Hint: inspect with read_file(path="{rel_path}", start_line=1, end_line={hint_end}) '
            f'or grep_search(pattern="...", path="{rel_path}").\n'
            f"--- HEAD ---\n{head}\n"
            f"{error_block}"
            f"--- ... ({omitted_desc}) ... ---\n"
            f"--- TAIL ---\n{tail}"
        )

    def _should_fold(self, state: RunState) -> bool:
        turn_ratio = state.turn / max(self.limits.max_turns, 1)
        cost_ratio = state.usage.cost_usd / max(self.limits.max_cost_usd, 1e-9)
        budget_ratio = max(turn_ratio, cost_ratio)
        return (
            state.turn > self.limits.compactor_fold_after_turns
            or budget_ratio >= self.limits.compactor_fold_budget_ratio
        )

    def _fold_window_bounds(self, messages: list[Message]) -> tuple[int, int]:
        """Return (prefix_end, recent_start) defining the foldable middle span."""
        prefix_end = 0
        for msg in messages:
            if msg.role in ("system", "user"):
                prefix_end += 1
            else:
                break

        assistant_indices = [
            idx for idx, msg in enumerate(messages) if msg.role == "assistant"
        ]
        if assistant_indices:
            last_asst = assistant_indices[-1]
            expected_tools = len(messages[last_asst].tool_calls)
            actual_tools = sum(1 for m in messages[last_asst + 1 :] if m.role == "tool")
            current_turn_complete = (
                actual_tools >= expected_tools if expected_tools > 0 else actual_tools > 0
            )
            keep_count = (
                self.recent_turns_to_keep
                if current_turn_complete
                else self.recent_turns_to_keep + 1
            )
            if len(assistant_indices) <= keep_count:
                return prefix_end, 0
            return prefix_end, assistant_indices[-keep_count]

        tool_indices = [idx for idx, msg in enumerate(messages) if msg.role == "tool"]
        if len(tool_indices) <= self.recent_turns_to_keep:
            return prefix_end, 0
        return prefix_end, tool_indices[-self.recent_turns_to_keep]

    def _record_patched_files(
        self, state: RunState, tool_call: ToolCall, result: ToolResult
    ) -> None:
        if tool_call.name != "apply_patch" or result.is_error or result.blocked:
            return
        if "patched_files" in result.metadata:
            raw_targets = result.metadata.get("patched_files") or []
        else:
            raw_targets = _extract_applied_patch_paths(result.output)
        if not isinstance(raw_targets, (list, tuple)):
            return
        normalized_targets = [
            norm
            for raw in raw_targets
            if isinstance(raw, str)
            and (norm := _normalize_pinned_path(raw, self.workspace_root))
        ]
        if not normalized_targets:
            return
        boundary_idx = len(state.messages)
        compaction_meta = state.metadata.setdefault("compaction", {})
        patched_before = compaction_meta.setdefault("patched_before", {})
        for norm in normalized_targets:
            patched_before[norm] = max(int(patched_before.get(norm, -1)), boundary_idx)

    def _fold_older_tool_messages(self, state: RunState, *, pending_chars: int = 0) -> None:
        if not self._should_fold(state):
            return
        prefix_end, recent_start = self._fold_window_bounds(state.messages)
        if recent_start <= prefix_end:
            return

        compaction_meta = state.metadata.get("compaction")
        raw_patched_before = (
            compaction_meta.get("patched_before")
            if isinstance(compaction_meta, dict)
            else None
        )
        patched_before = raw_patched_before if isinstance(raw_patched_before, dict) else None

        cost_ratio = state.usage.cost_usd / max(self.limits.max_cost_usd, 1e-9)
        if cost_ratio >= self.limits.compactor_pin_emergency_ratio:
            pinned_indices: set[int] = set()
        else:
            pinned_indices = _select_pinned_read_indices(
                state.messages,
                prefix_end,
                recent_start,
                max_files=self.limits.compactor_pin_max_files,
                max_chars=self.limits.compactor_pin_max_chars,
                max_total_chars=self.limits.compactor_pin_total_chars_cap,
                workspace_root=self.workspace_root,
                patched_before=patched_before,
                pending_chars=pending_chars,
            )

        to_fold: dict[int, Message] = {}
        for idx in range(prefix_end, recent_start):
            if idx in pinned_indices:
                continue
            msg = state.messages[idx]
            if msg.role == "tool" and not msg.content.startswith(FOLDED_MARKER):
                to_fold[idx] = msg

        if not to_fold:
            return

        invalidate_folded_signatures(state, to_fold)
        chars_saved = 0
        for msg in to_fold.values():
            orig_len = len(msg.content)
            msg.content = _fold_tool_message(msg)
            chars_saved += max(orig_len - len(msg.content), 0)
        newly_folded = len(to_fold)

        meta = state.metadata.setdefault("compaction", {})
        meta["fold_runs"] = int(meta.get("fold_runs", 0)) + 1
        meta["compacted_messages"] = int(meta.get("compacted_messages", 0)) + newly_folded
        meta["chars_saved"] = int(meta.get("chars_saved", 0)) + chars_saved
        meta["last_compacted_turn"] = state.turn

    def _effective_max_turns(self, state: RunState) -> int:
        if "effective_max_turns" in state.metadata:
            return int(state.metadata["effective_max_turns"])
        capped_rejections = min(
            max(state.rejection_count, 0),
            max(self.limits.max_rejections, 0),
        )
        extension = capped_rejections * self.limits.rejection_turn_extension
        extra_turns = int(state.metadata.get("extra_turns", 0) or 0)
        policy_limit = self.limits.max_turns + extension + extra_turns
        state_limit = state.max_turns + (
            extension if state.max_turns <= self.limits.max_turns else 0
        )
        return min(policy_limit, state_limit)

    def _active_elapsed_seconds(self, state: RunState, started_at: datetime, now: datetime) -> float:
        raw_elapsed = max((now - started_at).total_seconds(), 0.0)
        paused_seconds = float(state.metadata.get("paused_seconds", 0.0) or 0.0)
        if isinstance(state.metadata.get("paused_at"), str):
            paused_at = _parse_started_at(state.metadata["paused_at"])
            if paused_at is not None:
                paused_seconds += max((now - paused_at).total_seconds(), 0.0)
        return max(raw_elapsed - max(paused_seconds, 0.0), 0.0)

    def on_run_paused(self, state: RunState) -> None:
        """Record pause timestamp while waiting for human approval so review delay is excluded."""
        if "paused_at" not in state.metadata:
            state.metadata["paused_at"] = self._current_utc().isoformat()

    def on_run_resumed(self, state: RunState) -> None:
        """Accumulate elapsed pause duration into `paused_seconds` when resuming."""
        raw_paused_at = state.metadata.pop("paused_at", None)
        if raw_paused_at is None:
            return
        paused_at = _parse_started_at(raw_paused_at)
        if paused_at is None:
            return
        now = self._current_utc()
        delta = max((now - paused_at).total_seconds(), 0.0)
        state.metadata["paused_seconds"] = float(state.metadata.get("paused_seconds", 0.0) or 0.0) + delta

    def check_turn_budget(self, state: RunState) -> str:
        """Return an abort reason when cost or active wall-clock limits are reached, else ''."""
        now = self._current_utc()
        started_at = self._ensure_started_at(state, now)
        elapsed_seconds = self._active_elapsed_seconds(state, started_at, now)
        if elapsed_seconds >= self.limits.max_wall_clock_seconds:
            return (
                f"Wall-clock budget exceeded ({elapsed_seconds:.1f}s >= "
                f"{self.limits.max_wall_clock_seconds}s)."
            )
        if state.usage.cost_usd >= self.limits.max_cost_usd:
            return (
                f"Cost ceiling reached (${state.usage.cost_usd:.4f} >= "
                f"${self.limits.max_cost_usd:.4f})."
            )
        return ""

    @staticmethod
    def _has_remaining_batch_tools(state: RunState) -> bool:
        """Return True when the current tool batch has calls left after this pre-append result."""
        for position, msg in enumerate(reversed(state.messages), start=1):
            if msg.role != "tool":
                return msg.role == "assistant" and position < len(msg.tool_calls)
        return False

    def _check_hard_ceilings(self, state: RunState) -> str:
        budget_reason = self.check_turn_budget(state)
        if budget_reason:
            return budget_reason
        effective_max_turns = self._effective_max_turns(state)
        if state.turn == effective_max_turns and self._has_remaining_batch_tools(state):
            return ""
        if state.turn >= effective_max_turns:
            return (
                f"Turn ceiling reached ({state.turn}/{effective_max_turns} "
                f"with rejection_count={state.rejection_count})."
            )
        return ""

    def on_post_tool_use(
        self, state: RunState, tool_call: ToolCall, result: ToolResult
    ) -> PostToolDecision:
        """Spill large outputs, compact older tool messages, and enforce hard ceilings."""
        abort_reason = self._check_hard_ceilings(state)
        self._record_patched_files(state, tool_call, result)
        modified_output = self._spill_large_output(state, tool_call, result)
        pending_chars = len(
            modified_output if modified_output is not None else result.output
        )
        self._fold_older_tool_messages(state, pending_chars=pending_chars)

        abort_status: RunStatus | None = "ABORTED_BUDGET" if abort_reason else None
        if modified_output is not None:
            return PostToolDecision(
                action="modify",
                modified_output=modified_output,
                abort_status=abort_status,
                abort_reason=abort_reason,
            )
        return PostToolDecision(
            action="allow",
            abort_status=abort_status,
            abort_reason=abort_reason,
        )
