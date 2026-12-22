"""Integration Tests for GitHub Webhooks Receiver & Client.

Covers:
- HMAC signature verification (valid, invalid, missing).
- Event filtering (supported vs unsupported actions).
- PR payload parsing and URL extraction.
- Webhook endpoint integration with mock agent.
- Review payload generation and formatting.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Dict
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.integrations.github import (
    GitHubClient,
    PRInfo,
    ReviewComment,
    ReviewPayload,
    severity_badge,
)
from app.api.webhooks import set_github_client


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

WEBHOOK_SECRET = "test-webhook-secret-42"


def _make_pr_payload(
    action: str = "opened",
    owner: str = "acme-corp",
    repo: str = "audit-target",
    number: int = 99,
    title: str = "feat: add vault contract",
    sha: str = "abc123def456",
) -> Dict[str, Any]:
    """Build a minimal but realistic GitHub pull_request webhook payload."""
    return {
        "action": action,
        "pull_request": {
            "number": number,
            "title": title,
            "html_url": f"https://github.com/{owner}/{repo}/pull/{number}",
            "diff_url": f"https://github.com/{owner}/{repo}/pull/{number}.diff",
            "head": {"sha": sha},
        },
        "repository": {
            "name": repo,
            "owner": {"login": owner},
        },
    }


def _sign_payload(body: bytes, secret: str) -> str:
    """Compute the sha256 HMAC signature header value."""
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


@pytest.fixture()
def client_with_secret() -> GitHubClient:
    return GitHubClient(webhook_secret=WEBHOOK_SECRET, api_token="fake-token")


@pytest.fixture()
def client_no_secret() -> GitHubClient:
    return GitHubClient(webhook_secret="", api_token="")


@pytest.fixture()
def sample_pr_info() -> PRInfo:
    return PRInfo(
        owner="acme-corp",
        repo="audit-target",
        pull_number=99,
        title="feat: add vault contract",
        head_sha="abc123def456",
        html_url="https://github.com/acme-corp/audit-target/pull/99",
        action="opened",
    )


# ---------------------------------------------------------------------------
# 1. HMAC Signature Verification
# ---------------------------------------------------------------------------


class TestSignatureVerification:
    """Test X-Hub-Signature-256 HMAC verification."""

    def test_valid_signature(self, client_with_secret: GitHubClient) -> None:
        body = b'{"action": "opened"}'
        sig = _sign_payload(body, WEBHOOK_SECRET)
        assert client_with_secret.verify_signature(body, sig) is True

    def test_invalid_signature(self, client_with_secret: GitHubClient) -> None:
        body = b'{"action": "opened"}'
        wrong_sig = "sha256=0000000000000000000000000000000000000000000000000000000000000000"
        assert client_with_secret.verify_signature(body, wrong_sig) is False

    def test_tampered_body(self, client_with_secret: GitHubClient) -> None:
        original = b'{"action": "opened"}'
        sig = _sign_payload(original, WEBHOOK_SECRET)
        tampered = b'{"action": "closed"}'
        assert client_with_secret.verify_signature(tampered, sig) is False

    def test_missing_signature_header(self, client_with_secret: GitHubClient) -> None:
        body = b'{"action": "opened"}'
        assert client_with_secret.verify_signature(body, "") is False

    def test_malformed_signature_no_prefix(self, client_with_secret: GitHubClient) -> None:
        body = b'{"action": "opened"}'
        digest = hmac.new(WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest()
        assert client_with_secret.verify_signature(body, digest) is False

    def test_no_secret_configured(self, client_no_secret: GitHubClient) -> None:
        body = b'{"action": "opened"}'
        sig = _sign_payload(body, "any-secret")
        assert client_no_secret.verify_signature(body, sig) is False


# ---------------------------------------------------------------------------
# 2. Event Filtering
# ---------------------------------------------------------------------------


class TestEventFiltering:
    """Test is_supported_event classification."""

    @pytest.mark.parametrize("action", ["opened", "synchronize", "reopened"])
    def test_supported_pr_actions(self, action: str) -> None:
        assert GitHubClient.is_supported_event("pull_request", action) is True

    def test_unsupported_pr_action_closed(self) -> None:
        assert GitHubClient.is_supported_event("pull_request", "closed") is False

    def test_unsupported_event_push(self) -> None:
        assert GitHubClient.is_supported_event("push", "completed") is False

    def test_unsupported_event_issues(self) -> None:
        assert GitHubClient.is_supported_event("issues", "opened") is False

    def test_empty_event(self) -> None:
        assert GitHubClient.is_supported_event("", "") is False


# ---------------------------------------------------------------------------
# 3. PR Payload Parsing
# ---------------------------------------------------------------------------


class TestPRPayloadParsing:
    """Test parse_pr_payload and parse_pr_url."""

    def test_parse_pr_payload_standard(self) -> None:
        payload = _make_pr_payload()
        pr = GitHubClient.parse_pr_payload(payload)
        assert pr.owner == "acme-corp"
        assert pr.repo == "audit-target"
        assert pr.pull_number == 99
        assert pr.title == "feat: add vault contract"
        assert pr.head_sha == "abc123def456"
        assert "pull/99" in pr.html_url
        assert pr.action == "opened"

    def test_parse_pr_payload_synchronize(self) -> None:
        payload = _make_pr_payload(action="synchronize", sha="new-sha-789")
        pr = GitHubClient.parse_pr_payload(payload)
        assert pr.action == "synchronize"
        assert pr.head_sha == "new-sha-789"

    def test_full_name_property(self) -> None:
        payload = _make_pr_payload()
        pr = GitHubClient.parse_pr_payload(payload)
        assert pr.full_name == "acme-corp/audit-target"

    def test_api_base_property(self) -> None:
        payload = _make_pr_payload()
        pr = GitHubClient.parse_pr_payload(payload)
        assert pr.api_base == "https://api.github.com/repos/acme-corp/audit-target"

    def test_parse_pr_payload_empty(self) -> None:
        pr = GitHubClient.parse_pr_payload({})
        assert pr.owner == ""
        assert pr.repo == ""
        assert pr.pull_number == 0

    def test_parse_pr_url(self) -> None:
        owner, repo, num = GitHubClient.parse_pr_url(
            "https://github.com/acme-corp/audit-target/pull/42"
        )
        assert owner == "acme-corp"
        assert repo == "audit-target"
        assert num == 42

    def test_parse_pr_url_invalid(self) -> None:
        owner, repo, num = GitHubClient.parse_pr_url("https://example.com/not-a-pr")
        assert owner == ""
        assert num == 0


# ---------------------------------------------------------------------------
# 4. Review Payload & Formatting
# ---------------------------------------------------------------------------


class TestReviewPayload:
    """Test ReviewPayload serialization and review body formatting."""

    def test_review_payload_no_comments(self) -> None:
        review = ReviewPayload(body="All clear", event="APPROVE")
        d = review.to_api_dict()
        assert d["body"] == "All clear"
        assert d["event"] == "APPROVE"
        assert "comments" not in d

    def test_review_payload_with_comments(self) -> None:
        comment = ReviewComment(path="src/main.sol", line=42, body="Fix this")
        review = ReviewPayload(body="Issues found", event="REQUEST_CHANGES", comments=[comment])
        d = review.to_api_dict()
        assert len(d["comments"]) == 1
        assert d["comments"][0]["path"] == "src/main.sol"
        assert d["comments"][0]["line"] == 42

    def test_format_review_body_with_findings(self) -> None:
        static_results = {
            "summary": {"total_issues": 1, "critical": 1, "high": 0, "medium": 0, "low": 0, "passed_checks": 10},
            "findings": [
                {
                    "severity": "CRITICAL",
                    "title": "Reentrancy",
                    "file": "VaultDeposit.sol",
                    "lines": [22, 27],
                    "engine": "Semgrep",
                    "rule_id": "reentrancy-eth",
                    "cwe": "CWE-841",
                    "description": "State updated after call",
                    "remediation": "Use CEI pattern",
                },
            ],
        }
        body = GitHubClient.format_review_body("# Report", static_results)
        assert "AuditPulse AI" in body
        assert "CRITICAL" in body
        assert "Reentrancy" in body
        assert "VaultDeposit.sol" in body
        assert "CWE-841" in body
        assert "# Report" in body

    def test_format_review_body_no_findings(self) -> None:
        body = GitHubClient.format_review_body("Simple report", None)
        assert "AuditPulse AI" in body
        assert "Simple report" in body

    def test_build_inline_comments(self) -> None:
        findings = [
            {"severity": "MEDIUM", "title": "CORS issue", "file": "main.py", "lines": [10, 16],
             "description": "Wildcard", "remediation": "Fix origins"},
            {"severity": "CRITICAL", "title": "Reentrancy", "file": "vault.sol", "lines": [22],
             "description": "CEI violation", "remediation": "Reorder"},
        ]
        comments = GitHubClient.build_inline_comments(findings)
        assert len(comments) == 2
        assert comments[0].path == "main.py"
        assert comments[0].line == 16
        assert "MEDIUM" in comments[0].body
        assert comments[1].path == "vault.sol"
        assert comments[1].line == 22

    def test_build_inline_comments_skips_incomplete(self) -> None:
        findings = [
            {"severity": "LOW", "title": "Minor", "file": "", "lines": []},
            {"severity": "HIGH", "title": "Real", "file": "a.py", "lines": [5]},
        ]
        comments = GitHubClient.build_inline_comments(findings)
        assert len(comments) == 1
        assert comments[0].path == "a.py"

    def test_severity_badge(self) -> None:
        assert "CRITICAL" in severity_badge("CRITICAL")
        assert "MEDIUM" in severity_badge("medium")
        assert severity_badge("UNKNOWN") == "UNKNOWN"


# ---------------------------------------------------------------------------
# 5. Webhook Endpoint Integration Tests
# ---------------------------------------------------------------------------


class TestWebhookEndpoint:
    """Test the POST /api/v1/github/webhook endpoint via TestClient."""

    @pytest.fixture(autouse=True)
    def _setup_client(self) -> None:
        """Inject a GitHubClient with a known secret for every test."""
        client = GitHubClient(webhook_secret=WEBHOOK_SECRET, api_token="fake")
        set_github_client(client)
        yield
        set_github_client(None)

    @pytest.fixture()
    def app_client(self) -> TestClient:
        from app.main import app
        return TestClient(app)

    def _post_webhook(
        self,
        app_client: TestClient,
        payload: Dict[str, Any],
        event: str = "pull_request",
        sign: bool = True,
    ) -> Any:
        body = json.dumps(payload).encode()
        headers: Dict[str, str] = {"X-GitHub-Event": event}
        if sign:
            headers["X-Hub-Signature-256"] = _sign_payload(body, WEBHOOK_SECRET)
        return app_client.post("/api/v1/github/webhook", content=body, headers=headers)

    def test_accepted_on_valid_pr_opened(self, app_client: TestClient) -> None:
        payload = _make_pr_payload(action="opened")
        resp = self._post_webhook(app_client, payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "accepted"
        assert data["action"] == "opened"
        assert "acme-corp/audit-target#99" in data["pr"]

    def test_accepted_on_synchronize(self, app_client: TestClient) -> None:
        payload = _make_pr_payload(action="synchronize")
        resp = self._post_webhook(app_client, payload)
        assert resp.status_code == 200
        assert resp.json()["status"] == "accepted"

    def test_ignored_on_closed_action(self, app_client: TestClient) -> None:
        payload = _make_pr_payload(action="closed")
        resp = self._post_webhook(app_client, payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ignored"

    def test_ignored_on_push_event(self, app_client: TestClient) -> None:
        payload = {"ref": "refs/heads/main"}
        resp = self._post_webhook(app_client, payload, event="push")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ignored"

    def test_403_on_invalid_signature(self, app_client: TestClient) -> None:
        payload = _make_pr_payload()
        body = json.dumps(payload).encode()
        headers = {
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": "sha256=badbadbadbad",
        }
        resp = app_client.post("/api/v1/github/webhook", content=body, headers=headers)
        assert resp.status_code == 403

    def test_401_on_missing_signature(self, app_client: TestClient) -> None:
        payload = _make_pr_payload()
        body = json.dumps(payload).encode()
        headers = {"X-GitHub-Event": "pull_request"}
        # No X-Hub-Signature-256 header — client has a secret configured
        resp = app_client.post("/api/v1/github/webhook", content=body, headers=headers)
        assert resp.status_code == 401

    def test_400_on_invalid_json(self, app_client: TestClient) -> None:
        body = b"this is not json"
        sig = _sign_payload(body, WEBHOOK_SECRET)
        headers = {
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": sig,
        }
        resp = app_client.post("/api/v1/github/webhook", content=body, headers=headers)
        assert resp.status_code == 400

    def test_no_secret_skips_verification(self, app_client: TestClient) -> None:
        """When no webhook_secret is configured, verification is skipped."""
        set_github_client(GitHubClient(webhook_secret="", api_token=""))
        payload = _make_pr_payload()
        body = json.dumps(payload).encode()
        headers = {"X-GitHub-Event": "pull_request"}
        resp = app_client.post("/api/v1/github/webhook", content=body, headers=headers)
        assert resp.status_code == 200
        assert resp.json()["status"] == "accepted"

    def test_422_on_missing_pr_info(self, app_client: TestClient) -> None:
        """Payload that passes event filter but lacks repo/PR data → 422."""
        payload = {"action": "opened", "pull_request": {}, "repository": {}}
        resp = self._post_webhook(app_client, payload)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 6. Background Audit Task
# ---------------------------------------------------------------------------


class TestRunAuditAndComment:
    """Test the _run_audit_and_comment background coroutine."""

    @pytest.mark.anyio
    async def test_audit_runs_and_returns_result(self, sample_pr_info: PRInfo) -> None:
        """Verify agent invocation and review post are called."""
        from app.api.webhooks import _run_audit_and_comment

        client = GitHubClient(webhook_secret="", api_token="fake")

        # Mock post_review to avoid network calls
        client.post_review = AsyncMock(return_value={"id": 1})  # type: ignore[method-assign]

        result = await _run_audit_and_comment(sample_pr_info, client)

        assert result["pr"] == "acme-corp/audit-target#99"
        assert result["event"] in {"COMMENT", "REQUEST_CHANGES"}
        assert isinstance(result["findings_count"], int)
        # post_review should have been called exactly once
        client.post_review.assert_awaited_once()

    @pytest.mark.anyio
    async def test_critical_findings_trigger_request_changes(self, sample_pr_info: PRInfo) -> None:
        from app.api.webhooks import _run_audit_and_comment

        client = GitHubClient(webhook_secret="", api_token="fake")
        client.post_review = AsyncMock(return_value={"id": 2})  # type: ignore[method-assign]

        result = await _run_audit_and_comment(sample_pr_info, client)

        # The mock static_analysis_node always produces a CRITICAL finding
        assert result["event"] == "REQUEST_CHANGES"
        assert result["findings_count"] >= 1


# ---------------------------------------------------------------------------
# 7. Rate Limiting & Smart Diff Filtering Tests
# ---------------------------------------------------------------------------


class TestRateLimitingAndDiffFiltering:
    """Verify sliding-window rate limits and lockfile/minified/binary filtering."""

    def test_should_ignore_noise_files(self) -> None:
        from app.integrations.github import should_ignore_file

        for noisy in (
            "package-lock.json",
            "frontend/yarn.lock",
            "pnpm-lock.yaml",
            "static/vendor.min.js",
            "assets/styles.min.css",
            "docs/diagram.png",
            "images/logo.jpg",
            "whitepaper.pdf",
            "backend/__pycache__/main.cpython-314.pyc",
        ):
            assert should_ignore_file(noisy) is True, f"Expected ignore for {noisy}"

        for valid in (
            "backend/app/main.py",
            "contracts/VaultDeposit.sol",
            "frontend/app/page.tsx",
        ):
            assert should_ignore_file(valid) is False, f"Unexpected ignore for {valid}"

    def test_filter_pr_files_and_unified_diff(self) -> None:
        from app.integrations.github import filter_pr_files, filter_unified_diff

        files = [
            {"filename": "package-lock.json", "patch": "@@ -1 +1 @@\n+lock"},
            {"filename": "dist/app.min.js", "patch": "+eval('x')"},
            {"filename": "logo.png", "patch": ""},
            {"filename": "backend/app/service.py", "patch": "@@ -1 +1 @@\n+eval(user_input)"},
        ]
        kept, skipped = filter_pr_files(files)
        assert [f["filename"] for f in kept] == ["backend/app/service.py"]
        assert set(skipped) == {"package-lock.json", "dist/app.min.js", "logo.png"}

        raw_diff = (
            "diff --git a/yarn.lock b/yarn.lock\n"
            "index 111..222 100644\n"
            "--- a/yarn.lock\n"
            "+++ b/yarn.lock\n"
            "@@ -1 +1 @@\n"
            "+something\n"
            "diff --git a/backend/api.py b/backend/api.py\n"
            "index 333..444 100644\n"
            "--- a/backend/api.py\n"
            "+++ b/backend/api.py\n"
            "@@ -1 +1 @@\n"
            "+print('ok')\n"
        )
        filtered_diff, diff_skipped = filter_unified_diff(raw_diff)
        assert diff_skipped == ["yarn.lock"]
        assert "backend/api.py" in filtered_diff
        assert "yarn.lock" not in filtered_diff

    @pytest.mark.anyio
    async def test_webhook_audit_filters_pr_files_before_analysis(self, sample_pr_info: PRInfo) -> None:
        from app.api.webhooks import _run_audit_and_comment

        client = GitHubClient(webhook_secret="", api_token="fake")
        client.fetch_pr_files = AsyncMock(  # type: ignore[method-assign]
            return_value=[
                {"filename": "package-lock.json", "patch": "+API_KEY = 'secret1234567890'"},
                {"filename": "web/bundle.min.js", "patch": "+eval(x)"},
                {"filename": "app/handler.py", "patch": "@@ -1 +1 @@\n+def handle(x):\n+    return eval(x)"},
            ]
        )
        client.post_review = AsyncMock(return_value={"id": 3})  # type: ignore[method-assign]

        result = await _run_audit_and_comment(sample_pr_info, client)
        static_res = result["agent_result"]["static_analysis_results"]
        assert static_res["files_analyzed"] == ["app/handler.py"]
        assert set(static_res["skipped_files"]) == {"package-lock.json", "web/bundle.min.js"}
        assert any(f["file"] == "app/handler.py" for f in static_res["findings"])

    def test_webhook_endpoint_rate_limiting(self, monkeypatch) -> None:
        from app.api.rate_limit import reset_rate_limiter
        from app.main import app

        reset_rate_limiter()
        monkeypatch.setenv("RATE_LIMIT_WEBHOOK_PER_MIN", "2")
        set_github_client(GitHubClient(webhook_secret=WEBHOOK_SECRET, api_token="fake"))

        try:
            app_client = TestClient(app)
            payload = _make_pr_payload(action="closed")
            body = json.dumps(payload).encode()
            headers = {
                "X-GitHub-Event": "pull_request",
                "X-Hub-Signature-256": _sign_payload(body, WEBHOOK_SECRET),
            }

            for _ in range(2):
                resp = app_client.post("/api/v1/github/webhook", content=body, headers=headers)
                assert resp.status_code == 200

            resp_limited = app_client.post("/api/v1/github/webhook", content=body, headers=headers)
            assert resp_limited.status_code == 429
            assert "Retry-After" in resp_limited.headers
        finally:
            reset_rate_limiter()
            set_github_client(None)

