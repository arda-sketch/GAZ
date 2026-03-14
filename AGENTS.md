# AGENTS.md - Developer Guidelines for This Project

## Project Overview

This is the **AGENTIC RAG Legal Challenge** starter kit - a minimal, universal RAG framework for answering legal questions from DIFC court documents. The project consists of:

- `arlc/` - Core client library for API access and submissions
- `examples/` - Example RAG pipelines (LlamaIndex, LangChain)

## Build, Lint, and Test Commands

### Dependencies

Install dependencies:
```bash
pip install -r requirements.txt
```

For example dependencies (LlamaIndex, LangChain):
```bash
pip install -r examples/llamaindex/requirements.txt  # if exists
pip install -r examples/langchain/requirements.txt    # if exists
```

### Running Examples

```bash
cd GAZ/examples/llamaindex
python naive_rag_llamaindex.py

cd GAZ/examples/langchain
python naive_rag_langchain.py
```

### Testing

This project currently has **no test suite**. When adding tests:
- Use `pytest` as the test framework
- Place tests in a `tests/` directory at the project root
- Run a single test: `pytest tests/test_file.py::test_function_name`
- Run tests with coverage: `pytest --cov=arlc --cov-report=term-missing`

### Linting

This project does not currently enforce linting. However, when adding linting:
- Use `ruff` for linting and import sorting
- Run: `ruff check .`
- Run with auto-fix: `ruff check --fix .`
- Run formatter: `ruff format .`

## Code Style Guidelines

### General Principles

- Write clean, readable code prioritizing clarity over cleverness
- Use explicit over implicit
- Keep functions focused and small (under 50 lines when possible)
- Document complex logic with docstrings

### Imports

- Always use `from __future__ import annotations` for forward compatibility
- Order imports: standard library, third-party, local/relative
- Use explicit relative imports for package modules: `from arlc.client import ...`
- Add `# noqa: E402` comment when importing within examples after sys.path manipulation

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from arlc.client import EvaluationClient
from arlc.config import get_config
```

### Type Hints

- Use type hints for all function signatures and return types
- Use `X | None` syntax (Python 3.10+) over `Optional[X]`
- Use `object` for generic untyped parameters
- Use `pathlib.Path` for file paths instead of strings

```python
def process_file(path: Path) -> dict[str, Any]:
    """Process a file and return its contents."""
    content = path.read_text(encoding="utf-8")
    return {"path": str(path), "content": content}
```

### Naming Conventions

- **Classes**: PascalCase (e.g., `EvaluationClient`, `SubmissionBuilder`)
- **Functions/variables**: snake_case (e.g., `download_questions`, `submission_path`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `DEFAULT_TIMEOUT`, `API_VERSION`)
- **Private methods**: prefix with underscore (e.g., `_internal_method`)
- **Dataclass fields**: snake_case (matching variable convention)

### Dataclasses

- Use `@dataclass` for simple data containers
- Use `frozen=True` for immutable data structures
- Use `field(default_factory=list)` for mutable defaults

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen=True)
class RetrievalRef:
    """Source reference with page numbers."""
    doc_id: str
    page_numbers: list[int]

@dataclass
class SubmissionBuilder:
    """Answer builder with convenient save logic."""
    answers: list[SubmissionAnswer] = field(default_factory=list)
    target_path: Path | None = None
```

### Docstrings

- Use triple-quoted docstrings for all public functions and classes
- Follow Google-style or simple description format
- Include args/returns for complex functions

```python
def download_questions(self, target_path: str | Path | None = None) -> list[dict[str, Any]]:
    """
    Download questions and optionally save to disk.
    
    Args:
        target_path: Optional path to save questions JSON file.
    
    Returns:
        List of question dictionaries.
    """
```

### Error Handling

- Use explicit exception types rather than bare `except:`
- Include context in error messages
- Use `raise_for_status()` for HTTP responses
- Validate inputs early with clear error messages

```python
def submit_submission(self, submission_path: str | Path, code_archive_path: str | Path) -> dict[str, Any]:
    """Submit submission.json with code archive."""
    path = Path(submission_path)
    archive_path = Path(code_archive_path)
    if not archive_path.exists():
        raise FileNotFoundError(f"Code archive not found: {archive_path}")
    
    response = self._session.post(...)
    response.raise_for_status()
    return response.json()
```

### File Handling

- Always use `encoding="utf-8"` for text file operations
- Use `path.mkdir(parents=True, exist_ok=True)` for directory creation
- Use context managers (`with`) for file operations

### String Formatting

- Use f-strings for string interpolation
- Use `str/path.rstrip("/")` for URL/path normalization
- Use `json.dumps(..., ensure_ascii=False, indent=2)` for JSON output

### Conditional Imports

Use try/except for optional dependencies:

```python
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
```

### Context Managers

Support context manager protocol where appropriate:

```python
class SubmissionBuilder:
    def __enter__(self) -> "SubmissionBuilder":
        return self
    
    def __exit__(self, exc_type: type | None, exc_val: BaseException | None, exc_tb: object) -> None:
        if exc_type is None and self.target_path is not None:
            self.save(self.target_path)
```

### Configuration

- Use environment variables via `os.getenv()` with defaults
- Use `dataclasses` for configuration objects
- Provide `.env.example` file listing required variables
- Never commit secrets; use `.env` for local development

### Optional Dependencies Pattern

For features requiring optional packages:

```python
try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
```

### Code Organization

- Keep related functionality together in modules
- Use `__init__.py` to expose public API
- Define `__all__` for explicit exports
- Use private modules (prefix with `_`) for internal implementation

### Regular Expressions

- Compile regex patterns as module-level constants
- Use meaningful variable names for patterns
- Add comments explaining complex patterns

```python
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[/.-][a-z0-9]+)*")
_CASE_REF_RE = re.compile(r"\b[A-Z]{2,5}\s*\d{1,4}/\d{4}\b")
```

### JSON Handling

- Use `ensure_ascii=False` to preserve Unicode
- Use `indent=2` for pretty-printed output
- Specify encoding when writing to files

```python
path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
```

## Environment Setup

Copy `.env.example` to `.env` and configure:
- `EVAL_API_KEY` - Required evaluation API key
- `EVAL_BASE_URL` - API base URL (defaults to production)
- `OPENROUTER_API_KEY` - LLM access via OpenRouter
- `OPENAI_API_KEY` - Optional direct OpenAI access

## Submission Format

When building submissions:
1. Use `SubmissionBuilder` to construct answers
2. Include `Telemetry` with timing, retrieval refs, and usage metrics
3. Save to `submission.json` with pretty printing
4. Create `code_archive.zip` excluding generated files
