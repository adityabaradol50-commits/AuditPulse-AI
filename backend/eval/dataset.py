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

