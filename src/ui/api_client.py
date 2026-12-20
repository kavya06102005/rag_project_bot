"""A small typed client for the FastAPI backend, used by the Streamlit UI."""

import os
from typing import Any

import httpx

DEFAULT_API_URL = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")
# Evaluation of large document sets can take minutes.
TIMEOUT_SECONDS = 900


class ApiError(Exception):
    """A failed API call, with a message fit to show the user."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Store the message and the HTTP status, if there was a response."""
        super().__init__(message)
        self.status_code = status_code


def _error_message(response: httpx.Response) -> str:
    """Extract FastAPI's ``detail``, including validation error lists."""
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):
        detail = "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail) or f"HTTP {response.status_code}"


class ApiClient:
    """Call the backend and convert failures into ApiError."""

    def __init__(self, base_url: str = DEFAULT_API_URL, http: httpx.Client | None = None) -> None:
        """Connect to ``base_url``, or use an existing client (tests pass one)."""
        self.base_url = base_url
        self._http = http or httpx.Client(base_url=base_url, timeout=TIMEOUT_SECONDS)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:  # noqa: ANN401
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TransportError as error:
            raise ApiError(
                f"Cannot reach the API at {self.base_url}. Start it with: uvicorn src.api.app:app"
            ) from error
        if response.status_code >= 400:
            raise ApiError(_error_message(response), response.status_code)
        return response

    def health(self) -> bool:
        """Whether the API answers."""
        return self._request("GET", "/health").json().get("status") == "ok"

    def strategies(self) -> list[str]:
        """The chunking strategy names."""
        return self._request("GET", "/strategies").json()

    def documents(self) -> list[dict[str, Any]]:
        """The uploaded documents."""
        return self._request("GET", "/documents").json()

    def upload(self, name: str, content: bytes) -> dict[str, Any]:
        """Upload and index one document."""
        return self._request("POST", "/upload", files={"file": (name, content)}).json()

    def ask(self, question: str, strategy: str, k: int, retrieve_only: bool) -> dict[str, Any]:
        """Retrieve sources and, unless ``retrieve_only``, a cited answer."""
        body = {"question": question, "strategy": strategy, "k": k, "retrieve_only": retrieve_only}
        return self._request("POST", "/ask", json=body).json()

    def run_eval(self, k: int, strategies: list[str]) -> dict[str, Any]:
        """Run the evaluation and return the finished run."""
        return self._request("POST", "/eval", json={"k": k, "strategies": strategies}).json()

    def eval_runs(self) -> list[dict[str, Any]]:
        """Saved evaluation runs, newest first."""
        return self._request("GET", "/eval/results").json()

    def eval_result(self, run_id: str) -> dict[str, Any]:
        """One run's full results."""
        return self._request("GET", f"/eval/results/{run_id}").json()

    def eval_chart(self, run_id: str) -> bytes:
        """One run's chart as PNG bytes."""
        return self._request("GET", f"/eval/results/{run_id}/chart").content
