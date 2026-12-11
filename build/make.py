#!/usr/bin/env python3
"""Builds the package from this repository and checks what was built. Nothing is ever sent from here.

python3 build/make.py           builds dist/*.whl and dist/*.tar.gz   (needs: pip install build)
python3 build/make.py check     installs the built wheel into a new, empty environment with an empty home and
                                runs the tests and the three banks on it   (PYTEST_VERSION=8.3.4 of the environment
                                asks for one version of pytest)

The build runs in a temporary copy, so neither this folder nor any other environment is changed.
The banks are taken from package/etalon/data as they are: they are never written anew."""

import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "package", "etalon")
DIST = os.path.join(ROOT, "dist")
REPOSITORY = "DeanChugall/etalon"
BANKS = {"parliament": "bank_parliament", "sl-v2": "sl-v2", "cs-v1": "cs-v1"}  # the only banks that may go out
DATA = {"band_spread.npy"} | {name + ".etalon" for name in BANKS.values()}
SKIPPED = shutil.ignore_patterns("__pycache__", "*.bak*", "*.egg-info")


def version() -> str:
    """The version, which must be the same in the package and in pyproject.toml."""
    places = (os.path.join(PACKAGE, "__init__.py"), r'^__version__ = "(.+?)"'), (
        os.path.join(ROOT, "pyproject.toml"),
        r'^version = "(.+?)"',
    )
    found = [re.search(pattern, open(path, encoding="utf-8").read(), re.M).group(1) for path, pattern in places]
    if found[0] != found[1]:
        sys.exit(f"the version is {found[0]} in the package and {found[1]} in pyproject.toml")
    return found[0]


def refuse(names, what: str) -> None:
    """Only code, the page, the band spread and the three banks may be in what is built."""
    for name in names:
        base = os.path.basename(name)
        data = "etalon/data/" in name
        if ".bak" in base or (data and base not in DATA) or (base.endswith((".etalon", ".npy")) and not data):
            sys.exit(f"{what}: {name} must not be in the package - nothing was kept")


def readme_for_pypi(text: str) -> str:
    """PyPI shows only pictures with a full address and gives the headings no anchors."""
    github = f"https://github.com/{REPOSITORY}"
    banner = f"https://raw.githubusercontent.com/{REPOSITORY}/main/assets/etalon_banner.png?v={version()}"
    if 'src="assets/etalon_banner.png"' not in text:
        sys.exit("README.md has no banner (assets/etalon_banner.png)")
    text = text.replace('src="assets/etalon_banner.png"', f'src="{banner}"')
    text = text.replace('href="LICENSE"', f'href="{github}/blob/main/LICENSE"')
    return re.sub(r"\]\(#([a-z0-9-]+)\)", lambda m: f"]({github}#{m.group(1)})", text)


def make() -> None:
    files = sorted(os.path.relpath(f, os.path.dirname(PACKAGE)) for f in glob.glob(PACKAGE + "/data/*"))
    if {os.path.basename(f) for f in files} != DATA:
        sys.exit(f"package/etalon/data must hold exactly {sorted(DATA)}")
    print(f"building cawn-etalon {version()} ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="etalon-build-") as work:
        shutil.copytree(PACKAGE, os.path.join(work, "package", "etalon"), ignore=SKIPPED)
        shutil.copytree(os.path.join(ROOT, "tests"), os.path.join(work, "tests"), ignore=SKIPPED)
        for name in ("pyproject.toml", "LICENSE", "NOTICE"):
            shutil.copy(os.path.join(ROOT, name), work)
        text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
        with open(os.path.join(work, "README.md"), "w", encoding="utf-8") as out:
            out.write(readme_for_pypi(text))
        if subprocess.run([sys.executable, "-m", "build", "-q", work], cwd=tempfile.gettempdir()).returncode:
            sys.exit("the build did not end well (is it installed?  pip install build)")
        built = sorted(glob.glob(os.path.join(work, "dist", "*")))
        for path in built:
            if path.endswith(".whl"):
                refuse(zipfile.ZipFile(path).namelist(), os.path.basename(path))
            else:
                refuse(tarfile.open(path).getnames(), os.path.basename(path))
        shutil.rmtree(DIST, ignore_errors=True)
        os.makedirs(DIST)
        for path in built:
            shutil.copy2(path, DIST)
            print(f"   dist/{os.path.basename(path)}  {os.path.getsize(path) / 1e6:.2f} MB")


def check() -> None:
    wheel = os.path.join(DIST, f"cawn_etalon-{version()}-py3-none-any.whl")
    if not os.path.isfile(wheel):
        sys.exit("there is no wheel of this version in dist/: run  python3 build/make.py  first")
    with tempfile.TemporaryDirectory(prefix="etalon-check-") as work:
        home = os.path.join(work, "home")
        os.makedirs(home)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME") and not k.startswith("ETALON_")}
        env["HOME"] = env["USERPROFILE"] = home
        subprocess.run([sys.executable, "-m", "venv", os.path.join(work, "venv")], check=True)
        folder = os.path.join(work, "venv", "Scripts" if os.name == "nt" else "bin")
        python = os.path.join(folder, "python")
        wanted = os.environ.get("PYTEST_VERSION", "").strip()
        pytest = "pytest==" + wanted if wanted else "pytest"
        print("installing the wheel into a new environment ...", flush=True)
        subprocess.run([python, "-m", "pip", "install", "-q", wheel + "[hf]", pytest], check=True, env=env, cwd=home)
        shutil.copytree(os.path.join(ROOT, "tests"), os.path.join(home, "tests"), ignore=SKIPPED)  # away from package/: the installed copy is tested
        subprocess.run([python, "-m", "pytest", "-q", "tests"], check=True, env=env, cwd=home)
        shown = subprocess.run([os.path.join(folder, "etalon"), "banks"], capture_output=True, text=True, env=env, cwd=home).stdout
        print(shown)
        for name, file in BANKS.items():
            if not re.search(rf"^   {re.escape(name)}$", shown, re.M) or f"{os.sep}data{os.sep}{file}.etalon" not in shown:
                sys.exit(f"the bank {name} does not come with the installed package")
    print("the wheel is good: the tests pass and the three banks come with it")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["check"]):
        sys.exit(__doc__)
    check() if sys.argv[1:] else make()
