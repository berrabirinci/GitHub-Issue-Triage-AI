"""Build consistent text features for issue classification."""

TITLE_REPEAT = 8


def build_issue_text(title: str | None, body: str | None, fallback_text: str = "") -> str:
    """Give the issue title more weight while retaining its body."""
    title = (title or "").strip()
    body = (body or "").strip()

    if title:
        parts = [title] * TITLE_REPEAT
        if body:
            parts.append(body)
        return "\n".join(parts)

    return body or fallback_text.strip()
