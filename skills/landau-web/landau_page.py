#!/usr/bin/env python3
"""Make a web page that computes and plots a phase diagram with landau in the browser, from a CSV of free energies.

    landau_page.py runtime DIR [--wheel X.whl ...]      once: Python (Pyodide), landau and its dependencies, about 55 MB
    landau_page.py page OUT data.csv --runtime DIR ...  a folder to publish: index.html, data.csv, py/

Needs only the standard library. Run ``runtime`` with Python 3.14, the version Pyodide uses: it can then store
compiled bytecode, which roughly halves the start of the page.
"""
import argparse
import hashlib
import html
import importlib.util
import io
import json
import marshal
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYODIDE = "314.0.8"
PYTHON = (3, 14)
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
CORE = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]
COMPILED = ["numpy", "scipy", "pandas", "matplotlib", "shapely", "scikit-learn"]  # built for the browser by Pyodide
PURE = ["seaborn==0.13.2", "pyiron-snippets==1.5.1", "python-tsp==0.5.0"]
SKIP_PACKAGES = {"fonttools"}  # only for PDF and PostScript output
SKIP_FILES = ("/tests/", "/mpl-data/sample_data/", "/sklearn/datasets/data/", "/sklearn/datasets/images/", "/sklearn/datasets/descr/",
              "/ase/test/", "/ase/gui/", "/osqp/codegen/codegen_src/")
MAX_ZIP = 28e6  # artifacts take at most 32 MiB a file


def get(url, sha256=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "landau-page"}), timeout=300) as r:
        data = r.read()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        sys.exit(f"checksum mismatch: {url}")
    return data


def pypi(requirement, want_wheel=True):
    name, version = requirement.split("==")
    files = json.loads(get(f"https://pypi.org/pypi/{name}/{version}/json"))["urls"]
    wheel = [f for f in files if f["filename"].endswith("-none-any.whl")]
    pick = wheel or [f for f in files if f["packagetype"] == "sdist"]
    if want_wheel and not wheel:
        sys.exit(f"{requirement} has no pure-Python wheel on PyPI")
    return pick[0]["filename"], get(pick[0]["url"], pick[0]["digests"]["sha256"])


def wheel_files(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    return [(n, z.read(n)) for n in z.namelist() if not n.endswith("/")]


def landau_files(version):
    """landau from its wheel, or from the source archive if there is no wheel."""
    name, data = pypi(f"landau=={version}", want_wheel=False)
    if name.endswith(".whl"):
        return wheel_files(data)
    out = []
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            path = m.name.split("/", 1)[-1]
            if m.isfile() and (path.startswith("landau/") or path == "LICENSE"):
                out.append((path if path != "LICENSE" else f"landau-{version}.dist-info/LICENSE", t.extractfile(m).read()))
    return out


def compiled(name, source):
    """Bytecode for sourceless import, or None if this Python is not the page's Python."""
    if sys.version_info[:2] != PYTHON:
        return None
    try:
        code = compile(source, "/lib/python3.14/site-packages/" + name, "exec", dont_inherit=True)
    except SyntaxError:
        return None
    return importlib.util.MAGIC_NUMBER + bytes(12) + marshal.dumps(code)


def runtime(args):
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    for n in CORE:
        (out / n).write_bytes(get(CDN + n))
    lock = json.loads((out / "pyodide-lock.json").read_text())["packages"]
    names, todo = [], list(COMPILED + args.pyodide)
    while todo:
        n = todo.pop().lower().replace("_", "-")
        if n not in names and n not in SKIP_PACKAGES:
            names.append(n)
            todo += lock[n]["depends"]
    packages, files = {}, []
    for n in sorted(names):
        files.append(wheel_files(get(CDN + lock[n]["file_name"], lock[n]["sha256"])))
        packages[n] = lock[n]["version"]
    for req in PURE + args.pure:
        files.append(wheel_files(pypi(req)[1]))
        packages[req.split("==")[0]] = req.split("==")[1]
    for w in args.wheel:
        files.append(wheel_files(Path(w).read_bytes()))
        packages[Path(w).name.split("-")[0]] = Path(w).name.split("-")[1]
    files.append(landau_files(args.landau))
    packages["landau"] = args.landau
    site, z = [], None
    for package in files:
        for name, data in package:
            if any(s in "/" + name for s in SKIP_FILES):
                continue
            if z is None or z.fp.tell() > MAX_ZIP - len(data) / 2:
                if z:
                    z.close()
                site.append(f"site-packages-{len(site) + 1}.zip")
                z = zipfile.ZipFile(out / site[-1], "w", zipfile.ZIP_DEFLATED, compresslevel=9)
            code = compiled(name, data) if name.endswith(".py") else None
            z.writestr(name + "c" if code else name, code or data)
    z.close()
    (out / "runtime.json").write_text(json.dumps({"pyodide": PYODIDE, "site": site, "bytecode": sys.version_info[:2] == PYTHON,
                                                  "packages": packages}, indent=1))
    print(f"{out}: {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f} MB, landau {args.landau}")
    if sys.version_info[:2] != PYTHON:
        print("no bytecode: run this with Python 3.14 for a faster start of the page")


def page(args):
    out, run = Path(args.out), Path(args.runtime)
    info = json.loads((run / "runtime.json").read_text())
    names = [n for n in CORE + info["site"]]
    (out / "py").mkdir(parents=True, exist_ok=True)
    for old in (out / "py").iterdir():
        if old.name not in names:
            old.unlink()
    for n in names:
        shutil.copyfile(run / n, out / "py" / n)
    data = Path(args.csv).read_text()
    (out / "free-energies.csv").write_text(data)
    settings = {"data": "free-energies.csv", "site": info["site"], "source": args.source, "add_entropy": args.add_entropy}
    if args.element:
        settings["element"] = args.element
    if args.T:
        settings["T"] = args.T
    text = (HERE / "page.html").read_text()
    # '</' would end the script element that holds the text
    text = text.replace("__SETTINGS__", json.dumps(settings).replace("</", "<\\/"))
    text = text.replace("__PYTHON__", (HERE / "page.py").read_text()).replace("__TITLE__", html.escape(args.title))
    (out / "index.html").write_text(text)
    files = ["index.html", "free-energies.csv"] + ["py/" + n for n in names]
    print(json.dumps([{"as": f, "path": str((out / f).resolve())} for f in files]))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="cmd")
r = sub.add_parser("runtime", help="download and bundle Python, landau and its dependencies")
r.add_argument("dir")
r.add_argument("--landau", default="1.20.1", metavar="VERSION")
r.add_argument("--wheel", action="append", default=[], help="another wheel to include: pure Python or built for this Pyodide")
r.add_argument("--pure", action="append", default=[], metavar="NAME==VERSION", help="another pure-Python package from PyPI")
r.add_argument("--pyodide", action="append", default=[], metavar="NAME", help="another package of the Pyodide distribution")
g = sub.add_parser("page", help="write the folder to publish and print its files as JSON")
g.add_argument("out")
g.add_argument("csv", help="columns phase, c, T (K), F (eV/atom); one row per sample")
g.add_argument("--runtime", default=os.environ.get("LANDAU_WEB_RUNTIME"), required="LANDAU_WEB_RUNTIME" not in os.environ)
g.add_argument("--title", required=True)
g.add_argument("--element", help="element whose concentration is c")
g.add_argument("--source", default="", help="one line under the title: where the free energies come from")
g.add_argument("--T", nargs=2, type=float, metavar=("MIN", "MAX"), help="temperature range in K (default: that of the data)")
g.add_argument("--add-entropy", action="append", default=[], metavar="PHASE",
               help="solution phase whose F lacks the ideal mixing entropy (0 K energies, ordered cells)")
args = p.parse_args()
{"runtime": runtime, "page": page}.get(args.cmd, lambda _: p.print_help())(args)
