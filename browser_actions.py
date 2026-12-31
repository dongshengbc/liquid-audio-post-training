"""Strict pilot browser actions. Parsing never executes an action."""
import re

GRAMMAR_VERSION = "pilot-2"
GOBACK = "goback"
CLICK_PREFIX = "click|$id="
_CLICK = re.compile(re.escape(CLICK_PREFIX) + r"([1-9][0-9]{0,8})")


def click(target_id: int | str) -> str:
    action = f"{CLICK_PREFIX}{target_id}"
    if not _CLICK.fullmatch(action):
        raise ValueError(f"Invalid target ID: {target_id!r}")
    return action


def parse_action(action: str) -> int | None:
    """Return the click ID or None for goback. Reject noncanonical text."""
    if action == GOBACK:
        return None
    match = _CLICK.fullmatch(action)
    if not match:
        raise ValueError(f"Invalid browser action: {action!r}")
    return int(match[1])
