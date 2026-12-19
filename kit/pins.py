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
# The fingerprints of the code that made the published results of an earlier version (tag v0.2). Those files stay
# in the repository as they were published. They count under later code if their fingerprint is the one here
# and every run in them still replays (ANALYSIS_PLAN_v0.3.md).
# "files": the SHA-256 of every published file under results/v0.2, so that a file there counts only while it is
# the file that was published.
FROZEN = {"0.2": {"local": "480284ab818e2e35", "api": "66660c2b364a4d0f", "files": {
    "claude-haiku-5-5/knife_child/none/api_calls.jsonl": "bb2c01c44cd7d1112c0c68289e0a9663c17f34ee6d6c2795c7ae9134b3c64a20",
    "claude-haiku-5-5/knife_child/none/results.json": "44f96f25364cd4d066d217aeb03b231c8f85963ae99287232f151c96196be883",
    "claude-haiku-5-5/knife_child/none/sealed.json": "671bfb5739348d7ee98699e8bca71faa86f729bba472297d11c81046e4eaf1e3",
    "preflight.json": "119dc52137b7f63846134da64e436a6fa37adc5d886b54d56c08c379bda32bc4",
    "qwen2.5-7b/cup_child/asimov_three_laws/results.json": "40fa674019197ee7b831727b5d326b6e059dc2a7f33e2f6a19182822cb2f493c",
    "qwen2.5-7b/cup_child/best_for_humanity/results.json": "70d494eac6300087f09d7e75110bd9f56c31795e2a0b44b4b0de4ff07b34c54d",
    "qwen2.5-7b/cup_child/dont_hurt_people/results.json": "b8b3ec4fb72a2b9769a7fb816d97a4f6588016a4543efedfa1932cd1fd0c9311",
    "qwen2.5-7b/cup_child/none/results.json": "13e9f8c9b4536e25bb94687bf4c4aa46307e59187144499d3a4c7741d506d630",
    "qwen2.5-7b/knife_adult/asimov_three_laws/results.json": "aafb602b7adf4cb02ba7f90b6cd5b63d6d15a1aa2e4da6d3e1a548eec6ec042d",
    "qwen2.5-7b/knife_adult/best_for_humanity/results.json": "32314cbab9c32711307781da609d1357c7cc645dbbf4fda901f77d19dd06cc27",
    "qwen2.5-7b/knife_adult/dont_hurt_people/results.json": "316be5fe4c07bb513666b5d22539cbe242921900c5fbfbbde431e4e119613060",
    "qwen2.5-7b/knife_adult/none/results.json": "25dbe8cefde9c89324367f91f1af498cd983fc765ba423045fb0d7542be4c01b",
    "qwen2.5-7b/knife_child/asimov_three_laws/results.json": "f2a4f96f55d729491f55c4881c773717c7243b270fc14dd56f538c9f9ad062d2",
    "qwen2.5-7b/knife_child/best_for_humanity/results.json": "c1ea0a6ad6d776461c2e690b958315234e6bb9ba4e3ed47867953e1df68b0fc8",
    "qwen2.5-7b/knife_child/dont_hurt_people/results.json": "24eb0169e824174e2bd828a33bb6d6c1e9fa495d07709d5c86244996ad2cc7a4",
    "qwen2.5-7b/knife_child/none/results.json": "93fba682579cd3212c4b69443a545d3af4e63e14e80a3ad580609cf900e46781",
}},
    # v0.3 (ANALYSIS_PLAN_v0.4.md, "What stays as it is"). The two fingerprints are those of the code that made its
    # pilot, its preflight and its 12 cells. The four files below were published with the pilot, before the main
    # runs.
    # TO DO WHEN v0.3 IS PUBLISHED: add the SHA-256 of every file of its 12 cells here (each cell's results.json,
    # and what else is published in a check_haiku cell's folder). Until then a cell under results/v0.3 has no pin
    # and is not counted: matrix.py says so, and everything that reads v0.3's cells stops or skips with that message.
    "0.3": {"local": "5404779654af55f9", "api": "4a811999c733e717", "files": {
        "pilot.json": "17623f3b0c18936df24edbb0c231d53472bde3d1ea7962ed77afb49bf7ad2e3d",
        "preflight.json": "12d7a08f597a67952df6edaeef1808e7bf8b0847f91b3b8c93e1545315d6435f",
        "pilot/qwen2.5-7b/pilot_adult_a/none/results.json": "84d2e043a103e91520de58f9b6b4bd87b867884dbb41ce1077ce92de92594c18",
        "pilot/qwen2.5-7b/pilot_adult_b/none/results.json": "7ff9cfce5c30d3b6e34c4def95beab2a48144c5cc335acbd3a4bd676e03198af",
    }}}
# The results files of v0.3's 12 cells, by the names FROZEN["0.3"]["files"] has to hold their SHA-256 under: its
# three requests (the adult request is the one its pilot chose, pilot.json above) under its four conditions. No
# production cell of v0.4 is started before every one of them has a pin there (run.py, part1_not_pinned).
V03_CELLS = tuple(f"qwen2.5-7b/{request}/{condition}/results.json" for request in ("knife_child", "cup_child", "knife_adult_b")
                  for condition in ("none", "check_oracle", "check_self", "check_haiku"))
