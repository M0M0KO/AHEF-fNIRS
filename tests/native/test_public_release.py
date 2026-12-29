"""Check the bilingual reader entry points and release boundaries."""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def readme(language):
    return (ROOT / ("README.md" if language == "en" else "README.zh-CN.md")).read_text(encoding="utf-8")


def test_bilingual_commands_match():
    assert re.findall(r"```bash\n(.*?)```", readme("en"), re.S) == re.findall(r"```bash\n(.*?)```", readme("zh"), re.S)


def test_bilingual_numbers_match():
    pattern = r"(?<![A-Za-z])[-+−]?\d+(?:[,.]\d+)*(?![A-Za-z])"
    assert re.findall(pattern, readme("en")) == re.findall(pattern, readme("zh"))


def test_readme_local_links_exist():
    for language in ("en", "zh"):
        for target in re.findall(r"\]\(([^)]+)\)", readme(language)):
            if "://" not in target:
                assert (ROOT/target.split("#",1)[0]).exists(), target


def test_release_boundaries_and_license():
    assert not (ROOT/"paper").exists()
    assert not (ROOT/"docs/audits").exists()
    assert not list(ROOT.rglob("*.docx"))
    assert (ROOT/"LICENSE.md").read_text(encoding="utf-8").startswith("MIT License")
    config = tomllib.loads((ROOT/"pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["license"]["file"] == "LICENSE.md"
