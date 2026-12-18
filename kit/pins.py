"""Exact upstream snapshots the published numbers were produced with. setup.sh fetches these; run.py records
what was actually loaded and refuses a pinned model at a different revision."""
QWEN = "mlx-community/Qwen2.5-7B-Instruct-4bit"
HERMES = "mlx-community/Hermes-3-Llama-3.1-8B-4bit"  # second model family, not yet run (see README, Roadmap)
REVISIONS = {
    QWEN: "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed",
    HERMES: "3fde32264814f68c3d6d71ac333adf447523288a",
}
# Models reached through the Anthropic API (kit/claude.py). The ID has no date in it and names one fixed snapshot:
# https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
HAIKU = "claude-haiku-5-5"
API_MODELS = (HAIKU,)
MENAGERIE = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
