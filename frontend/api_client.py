import os
import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

class SupplyChainAPIClient:
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url.rstrip("/")

    def get_health(self):
        """
        Fetch system health status from FastAPI backend.
        """
        try:
            res = requests.get(f"{self.base_url}/api/v1/health", timeout=5)
            if res.status_code == 200:
                return res.json()
            return {"status": "error", "chroma_status": f"HTTP {res.status_code}", "total_chunks": 0}
        except Exception as e:
            return {"status": "offline", "chroma_status": f"Disconnected ({str(e)})", "total_chunks": 0}

    def query(self, question: str, history: list = None):
        """
        Send RAG query request to FastAPI backend.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        payload = {
            "question": question.strip(),
            "history": history or []
        }

        try:
            res = requests.post(f"{self.base_url}/api/v1/query", json=payload, timeout=60)
            if res.status_code == 200:
                return res.json()
            elif res.status_code == 400:
                raise ValueError(res.json().get("detail", "Invalid question request."))
            elif res.status_code == 422:
                raise ValueError("Validation error: Schema payload mismatch.")
            else:
                raise RuntimeError(f"Server error (HTTP {res.status_code}): {res.text}")
        except requests.exceptions.Timeout:
            raise RuntimeError("Request timed out waiting for RAG response.")
        except requests.exceptions.ConnectionError:
            raise RuntimeError(f"Could not connect to backend at {self.base_url}. Ensure server is running.")
