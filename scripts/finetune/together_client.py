"""Together client with the API key from a .env file (TOGETHERAIKEY), never printed."""
import os

from together import Together

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".env"))
ROOT_DIR = os.path.normpath(os.path.join(HERE, "..", ".."))


def api_key():
    key = os.environ.get("TOGETHER_API_KEY")
    if not key and os.path.exists(ENV):
        for line in open(ENV, encoding="utf-8"):
            name, _, value = line.strip().partition("=")
            if name.strip() in ("TOGETHERAIKEY", "TOGETHER_API_KEY"):
                key = value.strip().strip('"').strip("'")
    if not key:
        raise SystemExit("No Together key found")
    return key


def client():
    return Together(api_key=api_key())


MODELS = {
    "gemma4-31b": "google/gemma-4-31B-it",
    "qwen38-27b": "Qwen/Qwen3.8-27B",
    "gptoss120b": "openai/gpt-oss-120b",
    "gptoss20b": "openai/gpt-oss-20b",
}
