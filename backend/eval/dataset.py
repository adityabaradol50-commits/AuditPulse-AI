"""Evaluation Dataset and Benchmark Fixtures for AuditPulse AI Ragas Pipeline.

Contains ground-truth audit scenarios for smart contracts, API configurations,
and code security compliance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from datasets import Dataset


@dataclass
class BenchmarkItem:
    """Individual benchmark test case for RAG evaluation."""

    question: str
    contexts: List[str]
    ground_truth: str
    answer: str
    category: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "contexts": self.contexts,
            "ground_truth": self.ground_truth,
            "answer": self.answer,
            "category": self.category,
            "metadata": self.metadata,
        }


# Standard Benchmark Dataset Fixture for AuditPulse AI
BENCHMARK_ITEMS: List[BenchmarkItem] = [
    # 1. SWC-107 Reentrancy in Smart Contracts
    BenchmarkItem(
        question="Analyze VaultDeposit.sol for reentrancy vulnerabilities and explain the fix.",
        contexts=[
            (
                "function withdraw(uint256 amount) external {\n"
                "    require(balances[msg.sender] >= amount, 'Insufficient balance');\n"
                "    (bool success, ) = msg.sender.call{value: amount}('');\n"
                "    require(success, 'Transfer failed');\n"
                "    balances[msg.sender] -= amount;\n"
                "    emit Withdraw(msg.sender, amount);\n"
                "}"
            ),
            (
                "// OpenZeppelin Guidelines: Checks-Effects-Interactions pattern mandates modifying "
                "contract state before executing external calls to prevent recursive reentrancy."
            ),
        ],
        ground_truth=(
            "The withdraw() function modifies balances[msg.sender] after the external low-level transfer "
            "msg.sender.call. To prevent SWC-107 reentrancy, apply the Checks-Effects-Interactions pattern "
            "by subtracting the balance before the external call, or use OpenZeppelin ReentrancyGuard."
        ),
        answer=(
            "Critical vulnerability: SWC-107 Reentrancy in withdraw(). The contract sends Ether using "
            "msg.sender.call before updating balances[msg.sender]. Attackers can recursively call withdraw() "
            "before balance subtraction. Remedy: Update balances[msg.sender] -= amount before making the external "
            "call (Checks-Effects-Interactions) or apply nonReentrant modifier."
        ),
        category="smart_contract_security",
        metadata={"swc_id": "SWC-107", "severity": "CRITICAL"},
    ),
    # 2. Permissive Wildcard CORS Misconfiguration
    BenchmarkItem(
        question="Identify security risks in the FastAPI CORS middleware configuration in backend/app/main.py.",
        contexts=[
            (
                "app.add_middleware(\n"
                "    CORSMiddleware,\n"
                "    allow_origins=['*'],\n"
                "    allow_credentials=True,\n"
                "    allow_methods=['*'],\n"
                "    allow_headers=['*'],\n"
                ")"
            ),
            (
                "// OWASP API Security: Wildcard allow_origins='*' combined with allow_credentials=True "
                "violates origin isolation and creates CSRF vulnerabilities."
            ),
        ],
        ground_truth=(
            "Combining allow_origins=['*'] with allow_credentials=True creates a security flaw (CWE-942) "
            "allowing unauthorized cross-origin sites to steal credentials. Replace wildcard with an explicit list "
            "of allowed origins in production."
        ),
        answer=(
            "Medium severity finding: Permissive CORS configuration (CWE-942). The middleware enables wildcard "
            "origins (allow_origins=['*']) alongside allow_credentials=True. In production, this can expose "
            "authenticated sessions to CSRF and cross-origin leakage. Fix by setting allow_origins to explicit trusted domain URLs."
        ),
        category="api_security",
        metadata={"cwe_id": "CWE-942", "severity": "MEDIUM"},
    ),
    # 3. Dynamic State Ordering (Checks-Effects-Interactions)
    BenchmarkItem(
        question="Explain the state ordering mutation policy for token vault contracts.",
        contexts=[
            (
                "Checks-Effects-Interactions pattern:\n"
                "1. Checks: validate parameters and require conditions.\n"
                "2. Effects: update all state variables and balances.\n"
                "3. Interactions: invoke external contracts or low-level ether transfers."
            ),
            (
                "pragma solidity ^0.8.20;\n"
                "contract VaultDeposit {\n"
                "    mapping(address => uint256) public balances;\n"
                "}"
            ),
        ],
        ground_truth=(
            "The state ordering mutation policy requires internal contract state modifications to complete "
            "before any external calls take place, eliminating control-hijacking opportunities."
        ),
        answer=(
            "The state ordering mutation policy enforces the Checks-Effects-Interactions paradigm. Code must first check "
            "preconditions, apply internal state mutations (e.g. balance updates) second, and only execute external interactions "
            "last. This prevents state desynchronization and reentrancy."
        ),
        category="architecture_policy",
        metadata={"policy": "CEI-01", "severity": "HIGH"},
    ),
    # 4. Credential & Environment Variable Compliance
    BenchmarkItem(
        question="How should sensitive credentials and API keys be handled in the AuditPulse AI backend?",
        contexts=[
            (
                "# Environment Variables Example for AuditPulse AI Backend\n"
                "PORT=8000\n"
                "HOST=0.0.0.0\n"
                "QDRANT_URL=http://localhost:6333\n"
                "QDRANT_API_KEY=\n"
                "OPENAI_API_KEY=\n"
            ),
            (
                "python-dotenv loads configuration from .env into os.environ. Secrets must never be hardcoded "
                "in source code repositories."
            ),
        ],
        ground_truth=(
            "Sensitive credentials like OPENAI_API_KEY and QDRANT_API_KEY must be managed through environment "
            "variables loaded with python-dotenv, and excluded from version control via .gitignore."
        ),
        answer=(
            "All sensitive API keys and connection secrets must be stored in .env configuration files and loaded dynamically "
            "via python-dotenv. Never hardcode credentials into application code, and keep .env files committed to .gitignore."
        ),
        category="compliance",
        metadata={"standard": "SOC2-CC6.1", "severity": "HIGH"},
    ),
    # 5. SQL Injection via String Formatting
    BenchmarkItem(
        question="Detect SQL injection risks in the user lookup database query and provide the parameterized fix.",
        contexts=[
            (
                "def get_user_by_email(cursor, email: str):\n"
                "    query = f\"SELECT id, role FROM users WHERE email = '{email}'\"\n"
                "    cursor.execute(query)\n"
                "    return cursor.fetchone()"
            ),
            (
                "// OWASP CWE-89: Interpolating untrusted input directly into SQL queries causes SQL injection. "
                "Always use parameterized prepared statements with bind placeholders."
            ),
        ],
        ground_truth=(
            "The get_user_by_email query uses an f-string to interpolate email directly into SQL, causing CWE-89 SQL injection. "
            "Fix by passing parameterized bind parameters to cursor.execute with placeholders."
        ),
        answer=(
            "High severity SQL injection (CWE-89) in get_user_by_email: untrusted email input is formatted directly "
            "into the SQL query string. Remedy: Replace f-string interpolation with parameterized cursor.execute query placeholders."
        ),
        category="database_security",
        metadata={"cwe_id": "CWE-89", "severity": "CRITICAL"},
    ),
    # 6. Hardcoded API Secret Detection
    BenchmarkItem(
        question="Audit payment_gateway.py for hardcoded API secrets and explain remediation.",
        contexts=[
            (
                "STRIPE_SECRET_KEY = \"REDACTED_STRIPE_KEY_PLACEHOLDER\"\n"
                "def charge_customer(amount: int):\n"
                "    return stripe_client.charge(api_key=STRIPE_SECRET_KEY, amount=amount)"
            ),
            (
                "// CWE-798: Hardcoded credentials in source control allow secret leakage. "
                "Load secret tokens from os.environ or a dedicated secrets manager."
            ),
        ],
        ground_truth=(
            "STRIPE_SECRET_KEY is hardcoded in payment_gateway.py (CWE-798). Rotate the exposed key immediately and "
            "load credentials dynamically via os.environ or a secrets manager."
        ),
        answer=(
            "Critical finding in payment_gateway.py: hardcoded STRIPE_SECRET_KEY secret detected (CWE-798). "
            "Remediation: Revoke the committed secret key and load credentials via os.environ or a secrets manager."
        ),
        category="secrets_management",
        metadata={"cwe_id": "CWE-798", "severity": "CRITICAL"},
    ),
    # 7. Server-Side Request Forgery (SSRF)
    BenchmarkItem(
        question="Evaluate fetch_webhook_preview for SSRF vulnerabilities and describe mitigation controls.",
        contexts=[
            (
                "async def fetch_webhook_preview(target_url: str):\n"
                "    async with httpx.AsyncClient() as client:\n"
                "        resp = await client.get(target_url)\n"
                "        return resp.text"
            ),
            (
                "// OWASP CWE-918 SSRF Prevention: Validate URL schemes (https only), enforce an explicit host allowlist, "
                "and block loopback/private metadata IP ranges like 169.254.169.254 before outbound requests."
            ),
        ],
        ground_truth=(
            "fetch_webhook_preview forwards an unvalidated target_url directly to httpx, exposing internal services and "
            "cloud metadata endpoints to CWE-918 SSRF. Mitigate by enforcing https scheme validation, host allowlists, and blocking private IP ranges."
        ),
        answer=(
            "High severity SSRF vulnerability (CWE-918) in fetch_webhook_preview: unvalidated target_url allows attackers "
            "to probe internal networks and metadata endpoints. Mitigate with https scheme enforcement, host allowlists, and private IP blocking."
        ),
        category="network_security",
        metadata={"cwe_id": "CWE-918", "severity": "HIGH"},
    ),
    # 8. Path Traversal in File Download
    BenchmarkItem(
        question="Identify path traversal flaws in download_report and explain safe path resolution.",
        contexts=[
            (
                "@app.get('/reports/{filename}')\n"
                "def download_report(filename: str):\n"
                "    path = os.path.join('/var/app/reports', filename)\n"
                "    return FileResponse(path)"
            ),
            (
                "// CWE-22 Path Traversal: Resolve canonical paths with Path.resolve(), ensure the resolved path stays inside "
                "the base directory via is_relative_to(), and reject '../' sequences."
            ),
        ],
        ground_truth=(
            "download_report joins untrusted filename directly with os.path.join, enabling CWE-22 path traversal via '../' sequences. "
            "Fix by resolving canonical paths with Path.resolve() and verifying is_relative_to() against the base directory."
        ),
        answer=(
            "High severity path traversal (CWE-22) in download_report: unvalidated filename lets callers escape the reports directory "
            "using '../' sequences. Fix using Path.resolve() and enforcing is_relative_to() against the base reports directory."
        ),
        category="filesystem_security",
        metadata={"cwe_id": "CWE-22", "severity": "HIGH"},
    ),
    # 9. Insecure Deserialization via Pickle
    BenchmarkItem(
        question="Why is pickle.loads unsafe for cached session payloads and what is the secure alternative?",
        contexts=[
            (
                "import pickle, base64\n"
                "def load_session(cookie_b64: str):\n"
                "    raw = base64.b64decode(cookie_b64)\n"
                "    return pickle.loads(raw)"
            ),
            (
                "// CWE-502 Insecure Deserialization: pickle.loads executes arbitrary Python code via __reduce__ on untrusted bytes. "
                "Replace pickle with JSON serialization and HMAC integrity verification."
            ),
        ],
        ground_truth=(
            "Deserializing untrusted cookie payloads with pickle.loads enables arbitrary remote code execution (CWE-502). "
            "Replace pickle with JSON serialization protected by HMAC signature verification."
        ),
        answer=(
            "Critical insecure deserialization (CWE-502): pickle.loads on untrusted session payloads permits arbitrary code execution. "
            "Secure alternative: use JSON serialization paired with HMAC signature verification."
        ),
        category="serialization_security",
        metadata={"cwe_id": "CWE-502", "severity": "CRITICAL"},
    ),
    # 10. Missing Authentication / Authorization on Admin Endpoint
    BenchmarkItem(
        question="Review the delete_tenant FastAPI route for missing authentication and authorization controls.",
        contexts=[
            (
                "@router.delete('/admin/tenants/{tenant_id}')\n"
                "async def delete_tenant(tenant_id: str, db=Depends(get_db)):\n"
                "    await db.execute('DELETE FROM tenants WHERE id = :id', {'id': tenant_id})\n"
                "    return {'deleted': tenant_id}"
            ),
            (
                "// CWE-306 / CWE-862: Privileged administrative routes require verified authentication tokens and role-based "
                "authorization dependencies (e.g. Depends(require_admin_role))."
            ),
        ],
        ground_truth=(
            "The delete_tenant admin route lacks authentication and role authorization dependencies (CWE-306), letting unauthenticated callers delete tenants. "
            "Add Depends(require_admin_role) to enforce verified token authentication and admin RBAC."
        ),
        answer=(
            "Critical missing authentication and authorization (CWE-306) on delete_tenant admin route: any unauthenticated caller can delete tenants. "
            "Fix by adding authentication and role-based authorization dependency Depends(require_admin_role)."
        ),
        category="access_control",
        metadata={"cwe_id": "CWE-306", "severity": "CRITICAL"},
    ),
    # 11. Async TOCTOU Race Condition
    BenchmarkItem(
        question="Explain the async race condition in transfer_credits and how database locking resolves it.",
        contexts=[
            (
                "async def transfer_credits(account_id: str, amount: int, db):\n"
                "    balance = await db.fetch_balance(account_id)\n"
                "    if balance >= amount:\n"
                "        await db.debit(account_id, amount)"
            ),
            (
                "// CWE-362 Concurrent TOCTOU Race Condition: Reading balance and debiting across separate awaits lets concurrent "
                "requests double-spend. Use atomic conditional SQL updates or SELECT FOR UPDATE inside a transaction."
            ),
        ],
        ground_truth=(
            "Splitting fetch_balance and debit across async await points creates a CWE-362 TOCTOU race condition allowing concurrent double-spends. "
            "Resolve using an atomic conditional database update or SELECT FOR UPDATE locking inside a transaction."
        ),
        answer=(
            "High severity async TOCTOU race condition (CWE-362) in transfer_credits: concurrent requests can read the same balance "
            "between await calls and double-spend. Resolve via atomic database updates or SELECT FOR UPDATE transaction locking."
        ),
        category="concurrency_security",
        metadata={"cwe_id": "CWE-362", "severity": "HIGH"},
    ),
    # 12. OS Command Injection via subprocess shell=True
    BenchmarkItem(
        question="Analyze run_linter_job for OS command injection risks with subprocess shell=True.",
        contexts=[
            (
                "import subprocess\n"
                "def run_linter_job(repo_branch: str):\n"
                "    cmd = f'git checkout {repo_branch} && ruff check .'\n"
                "    return subprocess.run(cmd, shell=True, check=True)"
            ),
            (
                "// CWE-78 OS Command Injection: Passing interpolated strings with shell=True enables shell metacharacter injection. "
                "Use argument lists with shell=False and strict input validation."
            ),
        ],
        ground_truth=(
            "Constructing a shell command string with repo_branch and shell=True creates a CWE-78 OS command injection flaw. "
            "Fix by passing explicit argument lists to subprocess.run with shell=False and validating branch names."
        ),
        answer=(
            "Critical OS command injection (CWE-78) in run_linter_job: interpolated repo_branch with shell=True executes arbitrary shell commands. "
            "Remediate by passing argument lists with shell=False and validating input."
        ),
        category="system_security",
        metadata={"cwe_id": "CWE-78", "severity": "CRITICAL"},
    ),
    # 13. Stored Cross-Site Scripting (XSS) in React
    BenchmarkItem(
        question="Assess AuditCommentCard.tsx for XSS risks from dangerouslySetInnerHTML and recommend sanitization.",
        contexts=[
            (
                "export function AuditCommentCard({ markdownHtml }: { markdownHtml: string }) {\n"
                "  return <div dangerouslySetInnerHTML={{ __html: markdownHtml }} />;\n"
                "}"
            ),
            (
                "// CWE-79 Cross-Site Scripting: Rendering unsanitized HTML via dangerouslySetInnerHTML allows script execution. "
                "Sanitize HTML with DOMPurify.sanitize() or render plain React text nodes."
            ),
        ],
        ground_truth=(
            "AuditCommentCard renders unsanitized markdownHtml through dangerouslySetInnerHTML, exposing users to CWE-79 XSS. "
            "Sanitize content with DOMPurify.sanitize() before rendering or use safe React JSX components."
        ),
        answer=(
            "High severity XSS vulnerability (CWE-79) in AuditCommentCard.tsx: dangerouslySetInnerHTML renders untrusted HTML without sanitization. "
            "Mitigate by sanitizing HTML via DOMPurify.sanitize() or rendering escaped React JSX nodes."
        ),
        category="frontend_security",
        metadata={"cwe_id": "CWE-79", "severity": "HIGH"},
    ),
    # 14. Weak Cryptographic Password Hashing (MD5)
    BenchmarkItem(
        question="Why is hashlib.md5 unsuitable for password hashing in auth_service.py and how should it be upgraded?",
        contexts=[
            (
                "import hashlib\n"
                "def hash_password(password: str) -> str:\n"
                "    return hashlib.md5(password.encode('utf-8')).hexdigest()"
            ),
            (
                "// CWE-328 Weak Hash: Unsalted MD5 is trivially cracked with rainbow tables and GPUs. "
                "Upgrade password hashing to Argon2id or bcrypt with per-user cryptographic salts."
            ),
        ],
        ground_truth=(
            "hash_password uses unsalted MD5 (CWE-328), which is fast and vulnerable to brute-force and rainbow table attacks. "
            "Upgrade to Argon2id or bcrypt with unique per-user salts."
        ),
        answer=(
            "High severity cryptographic weakness (CWE-328) in auth_service.py: hashlib.md5 lacks salt and computational work factor for passwords. "
            "Upgrade to Argon2id or bcrypt with per-user cryptographic salts."
        ),
        category="cryptography",
        metadata={"cwe_id": "CWE-328", "severity": "HIGH"},
    ),
    # 15. Unvalidated Open Redirect in OAuth Callback
    BenchmarkItem(
        question="Inspect oauth_callback for open redirect vulnerabilities and specify allowlist validation.",
        contexts=[
            (
                "@app.get('/auth/callback')\n"
                "def oauth_callback(next_url: str = '/'):\n"
                "    return RedirectResponse(url=next_url)"
            ),
            (
                "// CWE-601 Open Redirect: Redirecting directly to user-supplied next_url enables phishing redirects. "
                "Restrict redirects to relative local paths or an explicit allowlist of trusted hosts."
            ),
        ],
        ground_truth=(
            "oauth_callback redirects directly to the untrusted next_url query parameter, creating a CWE-601 open redirect phishing vector. "
            "Validate that next_url is a safe relative path or matches an explicit host allowlist."
        ),
        answer=(
            "Medium severity open redirect (CWE-601) in oauth_callback: user-supplied next_url passes straight into RedirectResponse. "
            "Enforce relative path checks and an explicit trusted host allowlist before redirecting."
        ),
        category="api_security",
        metadata={"cwe_id": "CWE-601", "severity": "MEDIUM"},
    ),
]


def get_benchmark_dataset() -> List[Dict[str, Any]]:
    """Return the raw list of dictionary benchmark samples."""
    return [item.to_dict() for item in BENCHMARK_ITEMS]


def get_ragas_dataset(samples: Optional[List[Dict[str, Any]]] = None) -> Dataset:
    """Convert benchmark items into a Hugging Face / Ragas compatible Dataset."""
    items = samples if samples is not None else get_benchmark_dataset()

    data_dict = {
        "question": [item["question"] for item in items],
        "contexts": [item["contexts"] for item in items],
        "ground_truth": [item["ground_truth"] for item in items],
        "answer": [item["answer"] for item in items],
    }

    return Dataset.from_dict(data_dict)


def validate_dataset(samples: List[Dict[str, Any]]) -> bool:
    """Validate that benchmark samples conform to the required Ragas schema."""
    required_keys = {"question", "contexts", "ground_truth", "answer"}
    if not samples:
        return False

    for sample in samples:
        if not required_keys.issubset(sample.keys()):
            return False
        if not isinstance(sample["question"], str) or not sample["question"].strip():
            return False
        if not isinstance(sample["contexts"], list) or len(sample["contexts"]) == 0:
            return False
        if not isinstance(sample["ground_truth"], str) or not sample["ground_truth"].strip():
            return False
        if not isinstance(sample["answer"], str) or not sample["answer"].strip():
            return False

    return True

