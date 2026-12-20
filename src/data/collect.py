"""Collect labeled issues from public GitHub repositories as JSON Lines."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests

DEFAULT_REPOSITORIES = [
    "fastapi/fastapi",
    "mlflow/mlflow",
    "scikit-learn/scikit-learn",
    "pandas-dev/pandas",
    "pytest-dev/pytest",
    "pydantic/pydantic",
    "pallets/flask",
    "django/django",
    "sqlalchemy/sqlalchemy",
    "requests/requests",
]
GITHUB_API = "https://api.github.com"
PAGE_SIZE = 100  # GitHub's maximum page size for this endpoint.


def make_session() -> requests.Session:
    """Create an HTTP session, using a token if one is available in the environment."""
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "github-issue-triage-course-project",
        }
    )
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    return session


def get_issues(
    session: requests.Session,
    repository: str,
    limit: int,
    label: str | None = None,
    existing_keys: set[tuple[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Fetch up to `limit` new issues, optionally filtered by one label."""
    if existing_keys is None:
        existing_keys = set()

    url = f"{GITHUB_API}/repos/{repository}/issues"
    params: dict[str, Any] = {
        "state": "all",
        "sort": "created",
        "direction": "desc",
        "per_page": PAGE_SIZE,
    }
    if label:
        params["labels"] = label

    collected: list[dict[str, Any]] = []
    request_url = url
    request_params: dict[str, Any] | None = params

    while len(collected) < limit:
        response = session.get(request_url, params=request_params, timeout=30)
        if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
            reset_at = response.headers.get("X-RateLimit-Reset", "unknown")
            raise RuntimeError(
                "GitHub API rate limit reached. Set GITHUB_TOKEN and try again. "
                f"Rate limit reset timestamp: {reset_at}."
            )
        response.raise_for_status()
        page_items = response.json()
        if not isinstance(page_items, list):
            raise RuntimeError(f"Unexpected GitHub API response for {repository}.")

        for item in page_items:
            # The issues endpoint also returns pull requests; they are not issue examples.
            if "pull_request" in item:
                continue
            issue_key = (repository, item["number"])
            if issue_key in existing_keys:
                continue

            labels = [label["name"] for label in item.get("labels", []) if label.get("name")]
            collected.append(
                {
                    "repository": repository,
                    "issue_number": item["number"],
                    "title": item.get("title") or "",
                    "body": item.get("body") or "",
                    "state": item.get("state"),
                    "labels": labels,
                    "created_at": item.get("created_at"),
                    "updated_at": item.get("updated_at"),
                    "closed_at": item.get("closed_at"),
                    "comments": item.get("comments", 0),
                    "html_url": item.get("html_url"),
                }
            )
            existing_keys.add(issue_key)
            if len(collected) >= limit:
                break

        next_page = response.links.get("next", {}).get("url")
        if not next_page:
            break

        # GitHub may use cursor-based links (before/after) for large result sets.
        # Following the supplied URL supports both cursor and page-based pagination.
        request_url = next_page
        request_params = None

    return collected


def load_issue_keys(path: Path) -> set[tuple[str, int]]:
    """Load repository/issue-number keys from a JSONL file."""
    keys: set[tuple[str, int]] = set()
    if not path.exists():
        return keys

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                issue = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"Invalid JSON in {path} on line {line_number}."
                ) from error

            repository = issue.get("repository")
            issue_number = issue.get("issue_number")
            if not repository or issue_number is None:
                raise RuntimeError(
                    f"Missing repository or issue_number in {path}, "
                    f"line {line_number}."
                )
            keys.add((repository, issue_number))

    return keys


def collect(
    repositories: list[str],
    limit_per_repo: int,
    output: Path,
    label: str | None = None,
    exclude: Path | None = None,
) -> int:
    """Fetch issues, excluding keys already present in output or exclude."""
    if limit_per_repo < 1:
        raise ValueError("--limit-per-repo must be at least 1.")

    # Load existing records, indexed by repository and issue number.
    existing_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if output.exists():
        with output.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    issue = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"Invalid JSON in {output} on line {line_number}."
                    ) from error

                key = (issue.get("repository"), issue.get("issue_number"))
                if not key[0] or key[1] is None:
                    raise RuntimeError(
                        f"Missing repository or issue_number in {output}, "
                        f"line {line_number}."
                    )
                existing_by_key[key] = issue

    excluded_keys = (
        load_issue_keys(exclude)
        if exclude is not None and exclude.resolve() != output.resolve()
        else set()
    )

    session = make_session()
    added = 0

    for repository in repositories:
        label_description = f" with label '{label}'" if label else ""
        print(
            f"Fetching up to {limit_per_repo} new issues from "
            f"{repository}{label_description}..."
        )
        try:
            issues = get_issues(
                session,
                repository,
                limit_per_repo,
                label,
                set(existing_by_key) | excluded_keys,
            )
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if label and status == 422:
                print(
                    f"  Skipping {repository}: GitHub does not recognize the "
                    f"label '{label}' for this repository."
                )
                time.sleep(0.25)
                continue
            raise

        for issue in issues:
            key = (issue["repository"], issue["issue_number"])
            if key not in existing_by_key:
                existing_by_key[key] = issue
                added += 1

        print(f"  Received {len(issues)} issues.")
        time.sleep(0.25)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for issue in existing_by_key.values():
            file.write(json.dumps(issue, ensure_ascii=False) + "\n")

    print(f"Added {added} new issues.")
    print(f"Saved {len(existing_by_key)} unique issues to {output}")
    return len(existing_by_key)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect recent GitHub issues and their original labels as JSONL."
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=DEFAULT_REPOSITORIES,
        help="Repositories in owner/name format. Defaults to the configured projects.",
    )
    parser.add_argument(
        "--limit-per-repo",
        type=int,
        default=500,
        help="Maximum number of issues to collect from each repository (default: 500).",
    )
    parser.add_argument(
        "--label",
        help="Fetch only issues with this exact GitHub label.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/github_issues.jsonl"),
        help="Output JSONL path, relative to the project directory by default.",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        help="JSONL file whose existing repository/issue numbers must be skipped.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        collect(args.repos, args.limit_per_repo, args.output, args.label, args.exclude)
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        details = error.response.text if error.response is not None else str(error)
        print(
            f"GitHub API request failed (HTTP {status}): {error}. "
            f"GitHub response: {details} "
            "Check the repository names and your internet connection.",
            file=sys.stderr,
        )
        raise SystemExit(1) from error
    except (requests.RequestException, RuntimeError, ValueError) as error:
        print(f"Collection failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
