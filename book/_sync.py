# Copies the blog series into this book. Rerun after a post changes, then `quarto render` here:
#   python _sync.py [path to the athosdamiani checkout, default ../../athosdamiani]
# Each post becomes <slug>/index.qmd with the images it shows. Links between posts become links between chapters;
# the blog front matter is replaced by a chapter heading. Fails if a link to a post outside the book is left.
import pathlib, re, shutil, sys

HERE = pathlib.Path(__file__).resolve().parent
BLOG = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "../../athosdamiani").resolve() / "posts"

# slug -> chapter heading suffix; unnumbered chapters keep the part numbers equal to the chapter numbers
CHAPTERS = {
    "2026-12-15-mlops-on-databricks": " {.unnumbered}",
    "2026-12-15-mlops-to-llmops-twins": " {.unnumbered}",
    "2026-12-15-mlops-to-llmops-kubernetes": "",
    "2026-12-15-mlops-to-llmops-terraform": "",
    "2026-12-17-mlops-to-llmops-llm-basics": "",
    "2026-12-17-mlops-to-llmops-retrieval": "",
    "2026-12-17-mlops-to-llmops-evals": "",
    "2026-12-17-mlops-to-llmops-api-or-gpu": "",
    "2026-12-17-mlops-to-llmops-monitoring": "",
    "2026-12-17-mlops-to-llmops-end-to-end": "",
}
TITLES = {"2026-12-15-mlops-on-databricks": "Prologue: the churn pipeline on Databricks",
          "2026-12-15-mlops-to-llmops-twins": "Introduction: every MLOps idea has a twin"}


def chapter(slug, suffix):
    src = (BLOG / slug / "index.qmd").read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", src, re.S)
    front, body = m.group(1), src[m.end():]
    title = TITLES.get(slug) or re.sub(r"^From MLOps to LLMOps, part \d+: ", "",
                                       re.search(r'^title: "(.*)"$', front, re.M).group(1))
    title = title[0].upper() + title[1:]

    def link(mm):
        target, frag = mm.group(1), mm.group(2) or ""
        assert target in CHAPTERS, f"{slug}: link to a post outside the book: {target}"
        return f"](../{target}/index.qmd{frag})"
    body = re.sub(r"\]\(\.\./([0-9][^/)#]*)/?(#[^)]*)?\)", link, body)
    left = [l for l in re.findall(r"\]\((\.\./[^)]*)\)", body) if "/index.qmd" not in l]
    assert not left, f"{slug}: relative links left: {left}"

    out = HERE / slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    for img in sorted(set(re.findall(r"\]\(([^)\s/]+\.(?:png|jpg|gif|svg|webp))", body))):
        shutil.copy2(BLOG / slug / img, out / img)
    (out / "index.qmd").write_text(f"# {title}{suffix}\n{body}", encoding="utf-8")
    return title


if __name__ == "__main__":
    for slug, suffix in CHAPTERS.items():
        print(f"{slug}: {chapter(slug, suffix)}")
