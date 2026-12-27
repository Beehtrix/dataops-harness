from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from src.core.context import Message, RunState, ToolCall, ToolResult
from src.core.policy import AntiThrashPolicy, PoliciesConfig, load_policies
from src.hooks.base import PostToolDecision, PostToolUseHook

ANTI_THRASH_METADATA_KEY = "anti_thrash"
_FOLDABLE_TOOLS = frozenset({"read_file", "grep_search", "run_sql_readonly"})
_EMPTY_PATH_READ_DENIED = "Permission denied: Empty path is not permitted."


def _normalize_path(raw: str) -> str:
    cleaned = raw.replace("\\", "/").strip()
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned.lstrip("./")


def _normalize_tool_signature(tool_call: ToolCall) -> str:
    """Return a deterministic canonical JSON signature for (tool_name, arguments)."""
    serialized_args = json.dumps(
        tool_call.arguments,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return f"{tool_call.name}:{serialized_args}"


def _extract_patch_targets(tool_call: ToolCall, result: ToolResult) -> list[str]:
    """Resolve target workspace file paths touched by an apply_patch call."""
    if tool_call.name != "apply_patch":
        return []

    patched = result.metadata.get("patched_files")
    if isinstance(patched, list) and patched:
        targets: list[str] = []
        for entry in patched:
            norm = _normalize_path(str(entry))
            if norm and norm not in targets:
                targets.append(norm)
        return targets

    patch_text = str(tool_call.arguments.get("patch") or "")
    targets = []
    for line in patch_text.splitlines():
        if not line.startswith(("--- ", "+++ ")):
            continue
        raw_target = line[4:].split("\t", 1)[0].strip()
        if raw_target == "/dev/null":
            continue
        norm = _normalize_path(raw_target)
        if norm and norm not in targets:
            targets.append(norm)
    if targets:
        return targets

    fallback = tool_call.arguments.get("path") or tool_call.arguments.get("file_path")
    if isinstance(fallback, str) and fallback.strip():
        return [_normalize_path(fallback)]
    return []


def _current_assistant_index(state: RunState) -> int | None:
    for idx in range(len(state.messages) - 1, -1, -1):
        if state.messages[idx].role == "assistant":
            return idx
    return None


def pair_tool_calls_with_results(
    messages: Sequence[Message],
) -> list[tuple[ToolCall, int | None, Message | None]]:
    """Pair each assistant turn's tool calls with contiguous following tool messages.

    Matches non-empty IDs in FIFO order first, then pairs remaining unmatched calls
    positionally in FIFO order (covering empty and mismatched-empty tool call IDs).
    """
    paired: list[tuple[ToolCall, int | None, Message | None]] = []
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        if msg.role != "assistant" or not msg.tool_calls:
            idx += 1
            continue

        tool_entries: list[tuple[int, Message]] = []
        next_idx = idx + 1
        while next_idx < len(messages) and messages[next_idx].role == "tool":
            tool_entries.append((next_idx, messages[next_idx]))
            next_idx += 1

        results_by_id: dict[str, deque[int]] = {}
        for pos, (_, tmsg) in enumerate(tool_entries):
            if tmsg.tool_call_id:
                results_by_id.setdefault(tmsg.tool_call_id, deque()).append(pos)

        matched_pos: list[int | None] = [None] * len(msg.tool_calls)
        used_positions: set[int] = set()
        for tc_idx, tc in enumerate(msg.tool_calls):
            if not tc.id:
                continue
            queue = results_by_id.get(tc.id)
            if queue:
                pos = queue.popleft()
                matched_pos[tc_idx] = pos
                used_positions.add(pos)

        unmatched_positions = deque(
            pos for pos in range(len(tool_entries)) if pos not in used_positions
        )
        for tc_idx in range(len(msg.tool_calls)):
            if matched_pos[tc_idx] is None and unmatched_positions:
                matched_pos[tc_idx] = unmatched_positions.popleft()

        for tc, pos in zip(msg.tool_calls, matched_pos, strict=True):
            if pos is None:
                paired.append((tc, None, None))
            else:
                tool_msg_idx, tool_msg = tool_entries[pos]
                paired.append((tc, tool_msg_idx, tool_msg))

        idx = next_idx
    return paired


def _is_empty_path_read_denial(call: ToolCall, content: str) -> bool:
    return (
        call.name == "read_file"
        and not str(call.arguments.get("path") or "").strip()
        and content == _EMPTY_PATH_READ_DENIED
    )


def _legacy_foldable_calls(
    messages: Sequence[Message], call_counts: dict[str, int]
) -> dict[int, str]:
    foldable: dict[int, str] = {}
    patched: set[str] = set()
    for call, index, msg in reversed(pair_tool_calls_with_results(messages)):
        if index is None or msg is None or (msg.tool_name and msg.tool_name != call.name):
            continue
        content = msg.content
        if content.startswith("[Output spilled:"):
            content = content.partition("--- HEAD ---\n")[2]
        if content.startswith(
            (
                "BLOCKED by hook:",
                "Tool execution interrupted before checkpoint completion.",
                "Tool skipped: Run aborted by hook.",
            )
        ):
            continue
        if content.startswith("Permission denied:") and not _is_empty_path_read_denial(
            call, content
        ):
            continue
        if call.name == "apply_patch":
            result = ToolResult(tool_call_id=call.id, name=call.name, output=content)
            patched.update(_extract_patch_targets(call, result))
        elif call.name in _FOLDABLE_TOOLS:
            if (
                call.name == "read_file"
                and _normalize_path(str(call.arguments.get("path") or "")) in patched
            ):
                continue
            sig = _normalize_tool_signature(call)
            if sig in call_counts:
                foldable[index] = sig
    return foldable


class AntiThrashState(BaseModel):
    """Checkpoint-serializable thrash detection history stored in RunState.metadata."""

    step_index: int = 0
    strikes: int = 0
    last_strike_assistant_idx: int | None = None
    last_error_strike_assistant_idx: int | None = None
    call_counts: dict[str, int] = Field(default_factory=dict)
    read_sig_targets: dict[str, str] = Field(default_factory=dict)
    foldable_calls: dict[int, str] = Field(default_factory=dict)
    consecutive_errors: int = 0
    last_error_output: str = ""
    identical_error_streak: int = 0
    recent_file_edits: list[dict[str, Any]] = Field(default_factory=list)
    strike_reasons: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls, state: RunState) -> AntiThrashState:
        raw = state.metadata.get(ANTI_THRASH_METADATA_KEY)
        if not isinstance(raw, dict):
            return cls()
        tracker = cls.model_validate(raw)
        if "foldable_calls" not in raw and tracker.call_counts:
            tracker.foldable_calls = _legacy_foldable_calls(state.messages, tracker.call_counts)
        return tracker

    def save(self, state: RunState) -> None:
        state.metadata[ANTI_THRASH_METADATA_KEY] = self.model_dump(mode="json")


def invalidate_folded_signatures(state: RunState, message_indices: Iterable[int]) -> None:
    """Retire counted results at `state.messages` indices without changing strikes or streaks."""
    if ANTI_THRASH_METADATA_KEY not in state.metadata:
        return
    tracker = AntiThrashState.load(state)
    for index in message_indices:
        sig = tracker.foldable_calls.pop(index, None)
        if sig is None:
            continue
        if tracker.call_counts.get(sig, 0) <= 1:
            tracker.call_counts.pop(sig, None)
            tracker.read_sig_targets.pop(sig, None)
        else:
            tracker.call_counts[sig] -= 1
    tracker.save(state)


class AntiThrashHook(PostToolUseHook):
    """Detects repeat calls, error stagnation, and patch oscillation with a 2-strike breaker."""

    def __init__(
        self,
        policy: AntiThrashPolicy | None = None,
        policies: PoliciesConfig | None = None,
        recent_edit_window: int = 15,
    ) -> None:
        if policy is not None:
            self.policy = policy
        elif policies is not None:
            self.policy = policies.anti_thrash
        else:
            self.policy = load_policies().anti_thrash
        self.recent_edit_window = max(recent_edit_window, 1)

    def _check_repeated_call(
        self, tracker: AntiThrashState, tool_call: ToolCall, result: ToolResult, result_index: int
    ) -> str | None:
        sig = _normalize_tool_signature(tool_call)
        if tool_call.name in _FOLDABLE_TOOLS and (
            not result.blocked or _is_empty_path_read_denial(tool_call, result.output)
        ):
            tracker.foldable_calls[result_index] = sig
        count = tracker.call_counts.get(sig, 0) + 1
        tracker.call_counts[sig] = count

        if tool_call.name == "read_file":
            raw_path = str(tool_call.arguments.get("path") or "")
            if raw_path:
                tracker.read_sig_targets[sig] = _normalize_path(raw_path)

        if count >= self.policy.repeat_call_threshold:
            return (
                f"Repeated identical tool call {tool_call.name!r} "
                f"({count}x >= threshold {self.policy.repeat_call_threshold})"
            )
        return None

    def _check_error_stagnation(
        self, tracker: AntiThrashState, result: ToolResult
    ) -> str | None:
        if not result.is_error:
            tracker.consecutive_errors = 0
            tracker.last_error_output = ""
            tracker.identical_error_streak = 0
            return None

        tracker.consecutive_errors += 1
        normalized_err = result.output.strip()
        if normalized_err and normalized_err == tracker.last_error_output:
            tracker.identical_error_streak += 1
        else:
            tracker.last_error_output = normalized_err
            tracker.identical_error_streak = 1

        if tracker.identical_error_streak >= self.policy.error_stagnation_threshold:
            return (
                f"Identical error repeated {tracker.identical_error_streak}x "
                f"(>= threshold {self.policy.error_stagnation_threshold})"
            )
        if tracker.consecutive_errors >= self.policy.error_stagnation_threshold:
            return (
                f"Error stagnation: {tracker.consecutive_errors} consecutive tool errors "
                f"(>= threshold {self.policy.error_stagnation_threshold})"
            )
        return None

    def _check_file_oscillation(
        self, tracker: AntiThrashState, tool_call: ToolCall, result: ToolResult
    ) -> str | None:
        if result.blocked:
            return None
        targets = _extract_patch_targets(tool_call, result)
        if not targets:
            return None

        self._invalidate_read_cache_for_targets(tracker, targets)
        if result.is_error:
            return None

        cutoff = tracker.step_index - self.recent_edit_window
        tracker.recent_file_edits = [
            entry
            for entry in tracker.recent_file_edits
            if int(entry.get("step", 0)) > cutoff
        ]
        for path in targets:
            tracker.recent_file_edits.append({"path": path, "step": tracker.step_index})

        oscillating = []
        for path in targets:
            count = sum(1 for entry in tracker.recent_file_edits if entry["path"] == path)
            if count >= self.policy.file_oscillation_threshold:
                oscillating.append(f"{path} ({count}x)")

        if oscillating:
            return (
                "File edit oscillation in recent steps for "
                f"{', '.join(oscillating)} "
                f"(>= threshold {self.policy.file_oscillation_threshold})"
            )
        return None

    def _invalidate_read_cache_for_targets(
        self, tracker: AntiThrashState, targets: list[str]
    ) -> None:
        target_set = set(targets)
        stale_sigs = {
            sig for sig, path in tracker.read_sig_targets.items() if path in target_set
        }
        for sig in stale_sigs:
            tracker.call_counts.pop(sig, None)
            tracker.read_sig_targets.pop(sig, None)
        if stale_sigs:
            tracker.foldable_calls = {
                idx: sig for idx, sig in tracker.foldable_calls.items() if sig not in stale_sigs
            }

    def _build_nudge_message(self, strike: int, reasons: list[str]) -> Message:
        joined = "; ".join(reasons)
        return Message(
            role="user",
            content=(
                f"[ANTI-THRASH WARNING - Strike {strike}/{self.policy.strikes_before_abort}] "
                f"Detected thrashing behavior: {joined}. "
                "Stop repeating the same action or editing the same file blindly. "
                "Switch to a different diagnostic approach (for example, query_lineage, "
                "read_file on a different line range or related module, git_inspect, "
                "or run_sql_readonly with a revised query) before attempting another fix. "
                "A further thrash strike will abort this Run."
            ),
        )

    def on_post_tool_use(
        self, state: RunState, tool_call: ToolCall, result: ToolResult
    ) -> PostToolDecision:
        """Track thrashing signals and enforce the two-strike circuit breaker."""
        tracker = AntiThrashState.load(state)
        tracker.step_index += 1
        assistant_idx = _current_assistant_index(state)
        same_turn_struck = (
            assistant_idx is not None and tracker.last_strike_assistant_idx == assistant_idx
        )

        repeat_reason = self._check_repeated_call(tracker, tool_call, result, len(state.messages))
        error_reason = self._check_error_stagnation(tracker, result)
        oscillation_reason = self._check_file_oscillation(tracker, tool_call, result)
        signals = [repeat_reason, error_reason, oscillation_reason]
        reasons = [msg for msg in signals if msg is not None]

        if same_turn_struck:
            # Let the model read Strike 1's warning after the current parallel tool batch ends.
            if result.is_error and tracker.last_error_strike_assistant_idx == assistant_idx:
                tracker.consecutive_errors = 0
                tracker.last_error_output = ""
                tracker.identical_error_streak = 0
            tracker.save(state)
            return PostToolDecision(action="allow")

        if not reasons:
            tracker.save(state)
            return PostToolDecision(action="allow")

        if error_reason is not None:
            tracker.consecutive_errors = 0
            tracker.last_error_output = ""
            tracker.identical_error_streak = 0
            tracker.last_error_strike_assistant_idx = assistant_idx

        tracker.strikes += 1
        tracker.last_strike_assistant_idx = assistant_idx
        summary = "; ".join(reasons)
        tracker.strike_reasons.append(summary)
        tracker.save(state)

        if tracker.strikes >= self.policy.strikes_before_abort:
            return PostToolDecision(
                action="allow",
                abort_status="ABORTED_THRASH",
                abort_reason=(
                    f"Anti-thrash circuit breaker tripped "
                    f"(strike {tracker.strikes}/{self.policy.strikes_before_abort}): {summary}"
                ),
            )

        return PostToolDecision(
            action="allow",
            injected_messages=[self._build_nudge_message(tracker.strikes, reasons)],
        )
