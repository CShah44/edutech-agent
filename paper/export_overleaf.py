"""Export the three active manuscripts as independent Overleaf projects."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PAPER = Path(__file__).resolve().parent
TRACKS = ("architecture", "citation_handoff", "offline_inference")
SOURCE_SUFFIXES = {".tex", ".bib", ".cls", ".bst", ".sty", ".png", ".jpg", ".jpeg", ".pdf", ".eps"}
REQUIRED_FILES = {"main.tex", "references.bib", "llncs.cls", "splncs04.bst"}


def main():
    output = PAPER / "overleaf"
    output.mkdir(exist_ok=True)

    for track in TRACKS:
        source = PAPER / track
        files = []
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if not path.is_file() or any(part.startswith(".") for part in relative.parts):
                continue
            if path.suffix.lower() in SOURCE_SUFFIXES and relative != Path("main.pdf"):
                files.append(relative)

        missing = REQUIRED_FILES.difference(path.as_posix() for path in files)
        if missing:
            raise FileNotFoundError(f"{track} is missing {', '.join(sorted(missing))}")

        archive_path = output / f"{track}.zip"
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for relative in files:
                archive.write(source / relative, arcname=relative.as_posix())
        print(archive_path)


if __name__ == "__main__":
    main()
