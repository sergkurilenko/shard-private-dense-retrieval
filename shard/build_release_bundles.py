"""Build deterministic source archives for arXiv and JISA submission."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
FIXED_TIME = (2026, 8, 26, 0, 0, 0)


def add_file(archive: zipfile.ZipFile, source: Path, name: str) -> None:
    info = zipfile.ZipInfo(name.replace("\\", "/"), FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, source.read_bytes())


def write_bundle(name: str, members: list[tuple[Path, str]]) -> None:
    path = DIST / name
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source, arcname in sorted(members, key=lambda item: item[1]):
            if not source.is_file():
                raise FileNotFoundError(source)
            add_file(archive, source, arcname)
    print(f"Wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


def main() -> None:
    DIST.mkdir(exist_ok=True)
    figures = [
        path
        for path in (ROOT / "paper" / "figs").iterdir()
        if path.suffix.lower() in {".pdf", ".png"}
    ]
    arxiv = [
        (ROOT / "paper" / "paper_en.tex", "paper_en.tex"),
        (ROOT / "arxiv_abstract.txt", "arxiv_abstract.txt"),
        (ROOT / "arxiv_abstract_full.txt", "arxiv_abstract_full.txt"),
        *((path, f"figs/{path.name}") for path in figures),
    ]
    jisa = [
        (ROOT / "jisa" / name, name)
        for name in (
            "paper_jisa.tex",
            "body.tex",
            "refs.tex",
            "cover_letter.md",
            "highlights.txt",
        )
    ]
    jisa_body = (ROOT / "jisa" / "body.tex").read_text(encoding="utf-8")
    jisa_graphics = sorted(
        set(
            re.findall(
                r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}",
                jisa_body,
            )
        )
    )
    jisa.extend(
        (ROOT / "paper" / "figs" / name, Path(name).name)
        for name in jisa_graphics
    )
    write_bundle("article5-arxiv-source.zip", arxiv)
    write_bundle("article5-jisa-source.zip", jisa)


if __name__ == "__main__":
    main()
