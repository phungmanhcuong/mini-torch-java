"""Checks the documents: every relative link points at a file that exists, every Java class or tool a document names
in backticks exists, the generated benchmark part is there, and no number placeholder was left behind.
   python tools/check_docs.py          exit code 1 and one line per problem"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md")] + sorted((ROOT / "docs").glob("*.md"))
JAVA = {path.stem for path in (ROOT / "src").rglob("*.java")}
problems = []
for page in PAGES:
    text = page.read_text(encoding="utf-8")
    name = page.relative_to(ROOT)
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text) + re.findall(r'(?:src|srcset|href)="([^"#]+)"', text):
        if re.match(r"[a-z]+://|mailto:", target):
            continue
        if not (page.parent / target).exists():
            problems.append(f"{name}: the link {target} points at nothing")
    for word in re.findall(r"`([A-Z][A-Za-z0-9]+)\.java`", text):
        if word not in JAVA:
            problems.append(f"{name}: there is no class {word}")
    for tool in re.findall(r"`((?:tools|benchmarks)/[\w./-]+\.(?:py|sh))`", text):
        if not (ROOT / tool).exists():
            problems.append(f"{name}: there is no file {tool}")
    if "@@" in text:
        problems.append(f"{name}: a placeholder (@@...@@) was left in the text")
bench = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
if "| Work | mini-torch-java | PyTorch |" not in bench.split("<!-- results:start -->")[1].split("<!-- results:end -->")[0]:
    problems.append("docs/benchmarks.md: the results part is empty; run benchmarks/report.py")
print("\n".join(problems) if problems else f"documents: {len(PAGES)} pages checked, all links and names exist")
sys.exit(1 if problems else 0)
