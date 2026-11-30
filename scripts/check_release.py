"""Check the files proposed for GitHub and PyPI before publishing."""

import argparse
import json
import os
import subprocess
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

PACKAGE = "khipu_weave"
DATA_SUFFIXES = {".arrow", ".csv", ".feather", ".jsonl", ".parquet", ".tsv", ".xls", ".xlsx"}
CREDENTIAL_NAMES = {".netrc", ".pypirc", "credentials.json", "kaggle.json"}
CREDENTIAL_SUFFIXES = {".key", ".p12", ".pem", ".pfx"}


def check_path(name: str, location: str) -> None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"{location}: unsafe path {name!r}.")
    parts = {part.lower() for part in path.parts}
    filename = path.name.lower()
    suffix = path.suffix.lower()
    if suffix in DATA_SUFFIXES or ("datasets" in parts and name != "datasets/README.md"):
        raise ValueError(f"{location}: {name} is a dataset file. Keep it outside the release.")
    if (
        parts & {".git", ".kaggle", ".aws"}
        or filename in CREDENTIAL_NAMES
        or suffix in CREDENTIAL_SUFFIXES
        or ((filename == ".env" or filename.startswith(".env.")) and name != ".env.example")
    ):
        raise ValueError(f"{location}: {name} may contain repository history or credentials.")


def check_notebook(name: str, content: bytes, location: str) -> None:
    if not name.lower().endswith(".ipynb"):
        return
    try:
        notebook = json.loads(content)
    except ValueError as error:
        raise ValueError(f"{location}: {name} is not valid notebook JSON.") from error
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError(f"{location}: {name} has no notebook cell list.")
    for cell in notebook.get("cells", []):
        if (
            cell.get("outputs")
            or cell.get("attachments")
            or cell.get("execution_count") is not None
        ):
            raise ValueError(f"{location}: clear saved cell state and attachments from {name}.")
    if "widgets" in notebook.get("metadata", {}):
        raise ValueError(f"{location}: clear saved widget state from {name}.")


def checkout_files(root: Path) -> dict[str, bytes]:
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
    )
    files = {}
    for name in sorted({os.fsdecode(entry) for entry in listing.split(b"\0") if entry}):
        check_path(name, "Git checkout")
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Git checkout: {name} must be a regular file. Check staged removals.")
        content = path.read_bytes()
        check_notebook(name, content, "Git checkout")
        files[name] = content

    # A cleared working copy must not hide previously staged notebook output.
    unstaged = subprocess.check_output(
        ["git", "diff", "--name-only", "-z", "--", "*.ipynb"], cwd=root
    )
    for entry in filter(None, unstaged.split(b"\0")):
        name = os.fsdecode(entry)
        content = subprocess.check_output(["git", "show", f":{name}"], cwd=root)
        check_notebook(name, content, "Git index")
    return files


def sdist_files(path: Path) -> dict[str, bytes]:
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            top, _, name = member.name.partition("/")
            if top != path.name.removesuffix(".tar.gz") or not member.isfile() or name in files:
                raise ValueError(f"{path.name}: unexpected or duplicate member {member.name}.")
            check_path(name, path.name)
            with archive.extractfile(member) as stream:
                content = stream.read()
            check_notebook(name, content, path.name)
            files[name] = content
    return files


def wheel_files(path: Path) -> dict[str, bytes]:
    files = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename
            check_path(name, path.name)
            if name in files:
                raise ValueError(f"{path.name}: duplicate member {name}.")
            content = archive.read(member)
            check_notebook(name, content, path.name)
            files[name] = content
    return files


def check_archives(dist: Path, checkout: dict[str, bytes]) -> None:
    entries = list(dist.iterdir())
    sources, wheels = sorted(dist.glob("*.tar.gz")), sorted(dist.glob("*.whl"))
    if (
        len(entries) != 2
        or len(sources) != 1
        or len(wheels) != 1
        or any(not path.is_file() or path.is_symlink() for path in entries)
    ):
        raise ValueError(
            f"{dist}: keep only one source archive and one wheel in the upload folder."
        )
    source, wheel = sources[0], wheels[0]
    sdist, wheel_contents = sdist_files(source), wheel_files(wheel)
    generated = {"PKG-INFO", "setup.cfg"}
    for name, content in sdist.items():
        if name in generated or name.startswith(f"src/{PACKAGE}.egg-info/"):
            continue
        if checkout.get(name) != content:
            raise ValueError(
                f"{source.name}: {name} does not match the checkout. Rebuild the release."
            )
    expected_package = {
        name.removeprefix("src/"): content
        for name, content in checkout.items()
        if name.startswith(f"src/{PACKAGE}/")
    }
    expected_source = {f"src/{name}" for name in expected_package}
    expected_source.update(
        {
            "LICENSE",
            "MANIFEST.in",
            "PKG-INFO",
            "README.md",
            "datasets/README.md",
            "pyproject.toml",
            "scripts/check_release.py",
        }
    )
    expected_source.update(name for name in checkout if name.endswith(".ipynb"))
    if missing := expected_source - sdist.keys():
        raise ValueError(
            f"{source.name}: missing {', '.join(sorted(missing))}. Rebuild the release."
        )

    source_metadata = BytesParser().parsebytes(sdist["PKG-INFO"])
    version = source_metadata["Version"]
    if not version or source.name != f"{PACKAGE}-{version}.tar.gz":
        raise ValueError(f"{source.name}: filename and package metadata disagree.")
    dist_info = f"{PACKAGE}-{version}.dist-info/"
    metadata = BytesParser().parsebytes(wheel_contents.get(dist_info + "METADATA", b""))
    if any(
        metadata[key] != source_metadata[key] for key in ("Name", "Version", "License-Expression")
    ):
        raise ValueError(
            f"{wheel.name}: package name, version and license must match the source archive."
        )
    if wheel_contents.get(dist_info + "licenses/LICENSE") != checkout["LICENSE"]:
        raise ValueError(f"{wheel.name}: LICENSE does not match the checkout.")
    for name, content in wheel_contents.items():
        if not name.startswith(dist_info) and expected_package.get(name) != content:
            raise ValueError(
                f"{wheel.name}: {name} does not match the checkout. Rebuild the release."
            )
    if missing := expected_package.keys() - wheel_contents.keys():
        raise ValueError(
            f"{wheel.name}: missing {', '.join(sorted(missing))}. Rebuild the release."
        )
    print(f"Verified {len(checkout)} checkout files, {source.name}, and {wheel.name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, nargs="?", default=Path("dist"))
    args = parser.parse_args()
    try:
        check_archives(args.dist, checkout_files(Path(__file__).resolve().parents[1]))
    except (
        OSError,
        ValueError,
        tarfile.TarError,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(f"Release check failed. {error}") from None


if __name__ == "__main__":
    main()
