# Draws cover.png (900x1200) in the blog's house look, with _svg.py and headless Chrome:  python _make_cover.py
from _svg import Doc, HEAD, MUTED, TEXT, MINT, AMBER, PINK, SKY, LILAC

d = Doc(900, 1200)
d.panel(60, 60, 780, 1080, "churn-copilot / book", SKY)
d.text(110, 250, "from mlops", "title", HEAD)
d.text(110, 340, "to llmops", "title", HEAD)
d.text(110, 410, "one project, every number measured", "small", MUTED)
rows = [("churn model on Databricks", AMBER), ("Kubernetes + Terraform", LILAC), ("one LLM call, measured", MINT),
        ("retrieval with checks", MINT), ("evals and the gate", PINK), ("API or GPU", SKY),
        ("monitoring + guardrails", AMBER), ("end to end", MINT)]
for i, (label, c) in enumerate(rows):
    y = 500 + i * 62
    d.rect(110, y - 22, 26, 26, c)
    d.text(160, y, label, "lbl", TEXT)
d.text(110, 1080, "Athos Petri Damiani", "big", HEAD)
d.shot("cover")
