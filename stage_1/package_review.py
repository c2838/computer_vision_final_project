"""Build a clearly labeled review archive with the required Stage 1 root layout."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    stage_root = Path(__file__).resolve().parent
    output = stage_root / "Team08_Stage1_review.zip"
    essentials = ["stage1_report.pdf", "stage1_model.pth", "config.json",
                  "requirements.txt", "README.md"]
    for name in essentials:
        if not (stage_root / name).is_file():
            raise FileNotFoundError(name)
    files = [stage_root / name for name in essentials]
    files += sorted(path for path in (stage_root / "src").glob("*.py")
                    if path.name != "report.py")
    files += sorted(path for path in (stage_root / "results").rglob("*") if path.is_file())
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, (Path("Team08_Stage1") / path.relative_to(stage_root)).as_posix())
    if output.stat().st_size >= 1_000_000_000:
        raise ValueError("Stage 1 archive exceeds the conservative 1 GB limit")
    print(f"{output.name}: {len(files)} files, {output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
