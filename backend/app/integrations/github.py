"""GitHub API & Webhook Client for AuditPulse AI.

Handles:
- Incoming webhook signature verification (X-Hub-Signature-256).
- Pull request event parsing (opened, synchronize).
- PR diff fetching via GitHub REST API.
- Posting audit review comments back to pull requests.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import httpx


# ---------------------------------------------------------------------------
# Diff & File Noise Filtering Constants
# ---------------------------------------------------------------------------

IGNORED_FILENAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "npm-shrinkwrap.json",
    }
)

IGNORED_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".bmp",
        ".pdf",
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".exe",
        ".bin",
        ".zip",
        ".tar",
        ".gz",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".lock",
        ".map",
    }
)

IGNORED_COMPOUND_SUFFIXES = (".min.js", ".min.css", ".bundle.js", ".chunk.js")


def should_ignore_file(file_path: str) -> bool:
    """Return True if a PR file is a lockfile, minified asset, or binary artifact."""
    if not file_path:
        return True

    normalized = file_path.replace("\\", "/").strip().lower()
    basename = PurePosixPath(normalized).name

    if basename in IGNORED_FILENAMES:
        return True
    if any(normalized.endswith(suffix) for suffix in IGNORED_COMPOUND_SUFFIXES):
        return True
    suffix = PurePosixPath(normalized).suffix
    if suffix in IGNORED_EXTENSIONS:
        return True
    return False


def extract_code_from_patch(patch: str) -> str:
    """Convert a unified diff hunk/patch into analyzable source lines."""
    if not patch:
        return ""
    lines: List[str] = []
    for raw in patch.splitlines():
        if raw.startswith(("diff --git", "index ", "--- ", "+++ ", "@@")):
            continue
        if raw.startswith("-") and not raw.startswith("---"):
            continue
        if raw.startswith("+"):
            lines.append(raw[1:])
        elif raw.startswith(" "):
            lines.append(raw[1:])
        else:
            lines.append(raw)
    return "\n".join(lines)


def filter_pr_files(
    files: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Filter out lockfiles, minified assets, and binary files from PR file metadata."""
    kept: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for entry in files:
        filename = str(entry.get("filename") or entry.get("file_path") or "")
        if not filename or should_ignore_file(filename):
            if filename:
                skipped.append(filename)
            continue
        kept.append(entry)
    return kept, skipped


def filter_unified_diff(diff_text: str) -> Tuple[str, List[str]]:
    """Split a unified git diff by file and drop ignored lock/minified/binary files."""
    if not diff_text or not diff_text.strip():
        return "", []

    sections = re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE)
    kept_sections: List[str] = []
    skipped_files: List[str] = []

    for section in sections:
        if not section.strip():
            continue
        header_match = re.match(r"diff --git a/(.+?) b/(.+)", section.splitlines()[0])
        target_path = header_match.group(2).strip() if header_match else ""
        if target_path and should_ignore_file(target_path):
            skipped_files.append(target_path)
            continue
        kept_sections.append(section)

    return "".join(kept_sections), skipped_files


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class PRInfo:
    """Parsed pull request metadata extracted from a webhook payload."""

    owner: str
    repo: str
    pull_number: int
    title: str = ""
    head_sha: str = ""
    html_url: str = ""
    action: str = ""
    diff_url: str = ""
    changed_files: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def api_base(self) -> str:
        return f"https://api.github.com/repos/{self.owner}/{self.repo}"


@dataclass
class ReviewComment:
    """Individual inline review comment."""

    path: str
    line: int
    body: str
    side: str = "RIGHT"


@dataclass
class ReviewPayload:
    """Complete PR review payload for the GitHub API."""

    body: str
    event: str = "COMMENT"  # COMMENT | APPROVE | REQUEST_CHANGES
    comments: List[ReviewComment] = field(default_factory=list)

    def to_api_dict(self) -> Dict[str, Any]:
        """Serialize to GitHub REST API POST body."""
        payload: Dict[str, Any] = {
            "body": self.body,
            "event": self.event,
        }
        if self.comments:
            payload["comments"] = [
                {
                    "path": c.path,
                    "line": c.line,
                    "body": c.body,
                    "side": c.side,
                }
                for c in self.comments
            ]
        return payload


# ---------------------------------------------------------------------------
# Severity badge helper
# ---------------------------------------------------------------------------

_SEVERITY_BADGES: Dict[str, str] = {
    "CRITICAL": "🔴 CRITICAL",
    "HIGH": "🟠 HIGH",
    "MEDIUM": "🟡 MEDIUM",
    "LOW": "🔵 LOW",
    "INFO": "ℹ️ INFO",
}


def severity_badge(level: str) -> str:
    """Return a markdown severity badge string."""
    return _SEVERITY_BADGES.get(level.upper(), level)


# ---------------------------------------------------------------------------
# GitHubClient
# ---------------------------------------------------------------------------

class GitHubClient:
    """Client for GitHub webhook verification, PR data fetching, and review posting.

    Parameters
    ----------
    webhook_secret : str | None
        Shared HMAC secret for ``X-Hub-Signature-256`` verification.
        Falls back to ``GITHUB_WEBHOOK_SECRET`` env var.
    api_token : str | None
        Personal access token for GitHub REST API.
        Falls back to ``GITHUB_TOKEN`` env var.
    """

    SUPPORTED_EVENTS = {"pull_request"}
    SUPPORTED_ACTIONS = {"opened", "synchronize", "reopened"}

    def __init__(
        self,
        webhook_secret: Optional[str] = None,
        api_token: Optional[str] = None,
    ) -> None:
        self.webhook_secret: str = webhook_secret or os.getenv("GITHUB_WEBHOOK_SECRET", "")
        self.api_token: str = api_token or os.getenv("GITHUB_TOKEN", "")

    # ------------------------------------------------------------------
    # Webhook Signature Verification
    # ------------------------------------------------------------------

    def verify_signature(self, payload_body: bytes, signature_header: str) -> bool:
        """Verify the ``X-Hub-Signature-256`` HMAC digest.

        Parameters
        ----------
        payload_body : bytes
            Raw request body bytes.
        signature_header : str
            Value of ``X-Hub-Signature-256`` header (``sha256=<hex>``).

        Returns
        -------
        bool
            ``True`` if the signature is valid.
        """
        if not self.webhook_secret:
            return False

        if not signature_header or not signature_header.startswith("sha256="):
            return False

        expected = hmac.new(
            self.webhook_secret.encode("utf-8"),
            payload_body,
            hashlib.sha256,
        ).hexdigest()

        received = signature_header.removeprefix("sha256=")
        return hmac.compare_digest(expected, received)

    # ------------------------------------------------------------------
    # Event Parsing
    # ------------------------------------------------------------------

    @classmethod
    def is_supported_event(cls, event_type: str, action: str) -> bool:
        """Check if the event type and action are handled by AuditPulse AI."""
        return event_type in cls.SUPPORTED_EVENTS and action in cls.SUPPORTED_ACTIONS

    @staticmethod
    def parse_pr_payload(payload: Dict[str, Any]) -> PRInfo:
        """Extract ``PRInfo`` from a GitHub ``pull_request`` webhook payload."""
        pr = payload.get("pull_request", {})
        repo = payload.get("repository", {})

        owner = repo.get("owner", {}).get("login", "")
        repo_name = repo.get("name", "")
        pull_number = pr.get("number", 0)

        return PRInfo(
            owner=owner,
            repo=repo_name,
            pull_number=pull_number,
            title=pr.get("title", ""),
            head_sha=pr.get("head", {}).get("sha", ""),
            html_url=pr.get("html_url", ""),
            action=payload.get("action", ""),
            diff_url=pr.get("diff_url", ""),
        )

    @staticmethod
    def parse_pr_url(url: str) -> Tuple[str, str, int]:
        """Extract ``(owner, repo, pull_number)`` from a GitHub PR URL.

        Parameters
        ----------
        url : str
            Full GitHub PR URL, e.g. ``https://github.com/org/repo/pull/42``.

        Returns
        -------
        tuple[str, str, int]
            ``(owner, repo, pull_number)`` or ``("", "", 0)`` on failure.
        """
        match = re.match(
            r"https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/pull[s]?/(\d+)",
            url,
        )
        if match:
            return match.group(1), match.group(2), int(match.group(3))
        return "", "", 0

    # ------------------------------------------------------------------
    # GitHub REST API — Fetch PR Diff
    # ------------------------------------------------------------------

    def _auth_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "AuditPulse-AI/0.1",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    async def fetch_pr_diff(self, pr_info: PRInfo) -> str:
        """Fetch the unified diff for a pull request.

        Returns the raw diff text, or an empty string on failure.
        """
        url = f"{pr_info.api_base}/pulls/{pr_info.pull_number}"
        headers = self._auth_headers()
        headers["Accept"] = "application/vnd.github.v3.diff"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                return resp.text
        except httpx.HTTPError:
            return ""

    async def fetch_pr_files(self, pr_info: PRInfo) -> List[Dict[str, Any]]:
        """Fetch the list of changed files for a pull request."""
        url = f"{pr_info.api_base}/pulls/{pr_info.pull_number}/files"
        headers = self._auth_headers()

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                return resp.json()  # type: ignore[no-any-return]
        except httpx.HTTPError:
            return []

    # ------------------------------------------------------------------
    # GitHub REST API — Post PR Review
    # ------------------------------------------------------------------

    async def post_review(
        self,
        pr_info: PRInfo,
        review: ReviewPayload,
    ) -> Dict[str, Any]:
        """Post a pull request review via the GitHub API.

        Returns the API response body on success, or an error dict.
        """
        url = f"{pr_info.api_base}/pulls/{pr_info.pull_number}/reviews"
        headers = self._auth_headers()

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json=review.to_api_dict(),
                )
                resp.raise_for_status()
                return resp.json()  # type: ignore[no-any-return]
        except httpx.HTTPError as exc:
            return {"error": str(exc), "status": "failed"}

    # ------------------------------------------------------------------
    # Report Formatting
    # ------------------------------------------------------------------

    @staticmethod
    def format_review_body(
        report_markdown: str,
        static_results: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build the executive summary review body from agent output.

        Wraps the synthesis report with severity badges and header branding.
        """
        lines: List[str] = [
            "## 🛡️ AuditPulse AI — Automated Security Review\n",
        ]

        if static_results:
            summary = static_results.get("summary", {})
            findings = static_results.get("findings", [])

            lines.append("### Scan Summary\n")
            lines.append(f"| Metric | Count |")
            lines.append(f"|--------|-------|")
            lines.append(f"| Total Issues | {summary.get('total_issues', 0)} |")
            lines.append(f"| {severity_badge('CRITICAL')} | {summary.get('critical', 0)} |")
            lines.append(f"| {severity_badge('HIGH')} | {summary.get('high', 0)} |")
            lines.append(f"| {severity_badge('MEDIUM')} | {summary.get('medium', 0)} |")
            lines.append(f"| {severity_badge('LOW')} | {summary.get('low', 0)} |")
            lines.append(f"| Passed Checks | {summary.get('passed_checks', 0)} |")
            lines.append("")

            if findings:
                lines.append("### Findings Detail\n")
                for idx, f in enumerate(findings, 1):
                    sev = severity_badge(f.get("severity", "INFO"))
                    lines.append(
                        f"**{idx}. {sev} — {f.get('title', 'Untitled')}**\n"
                    )
                    lines.append(f"- **File:** `{f.get('file', '')}`")
                    line_nums = f.get("lines", [])
                    if line_nums:
                        lines.append(f"- **Lines:** {line_nums[0]}–{line_nums[-1]}")
                    lines.append(f"- **Engine:** {f.get('engine', '')} (`{f.get('rule_id', '')}`)")
                    if f.get("cwe"):
                        lines.append(f"- **CWE:** {f['cwe']}")
                    lines.append(f"- **Detail:** {f.get('description', '')}")
                    lines.append(f"- **Remediation:** {f.get('remediation', '')}\n")

        if report_markdown:
            lines.append("---\n")
            lines.append(report_markdown)

        lines.append("\n---\n*Generated by AuditPulse AI v0.1.0*")
        return "\n".join(lines)

    @staticmethod
    def should_ignore_file(file_path: str) -> bool:
        """Return True for lockfiles, minified assets, and binary files."""
        return should_ignore_file(file_path)

    @staticmethod
    def filter_pr_files(
        files: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Separate analyzable PR files from lockfiles, binaries, and minified assets."""
        return filter_pr_files(files)

    @staticmethod
    def filter_unified_diff(diff_text: str) -> Tuple[str, List[str]]:
        """Filter ignored files out of a multi-file unified diff."""
        return filter_unified_diff(diff_text)

    @staticmethod
    def build_inline_comments(
        findings: List[Dict[str, Any]],
    ) -> List[ReviewComment]:
        """Convert static analysis findings into inline PR review comments."""
        comments: List[ReviewComment] = []
        for finding in findings:
            file_path = finding.get("file", "")
            line_nums = finding.get("lines", [])
            if not file_path or not line_nums:
                continue

            sev = severity_badge(finding.get("severity", "INFO"))
            body = (
                f"**{sev}** — {finding.get('title', '')}\n\n"
                f"{finding.get('description', '')}\n\n"
                f"**Remediation:** {finding.get('remediation', '')}"
            )
            comments.append(
                ReviewComment(
                    path=file_path,
                    line=line_nums[-1],
                    body=body,
                )
            )
        return comments

