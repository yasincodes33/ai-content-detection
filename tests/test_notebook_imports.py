"""Notebook hücrelerini çalıştırmadan proje içi importları denetler."""
import ast
import json
import re
import symtable
from functools import lru_cache

from src.config import ROOT


@lru_cache
def exports(module):
    path = ROOT.joinpath(*module.split("."))
    source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    assert source.is_file(), f"Modül bulunamadı: {module}"
    symbols = symtable.symtable(source.read_text(encoding="utf-8"), str(source), "exec")
    names = {s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported()}
    if path.is_dir():
        names.update(p.stem for p in path.glob("*.py"))
    return names


def test_project_imports_in_notebooks():
    checked = 0
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        if path.name == "32_evidence_card.ipynb":
            assert cells[0]["id"] == "archive-g3" and "157e92d" in "".join(cells[0]["source"])
            continue
        for i, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if not re.search(r"(?m)^\s*(from|import) (src|experiments|realis)\b", source):
                continue
            # IPython komutlarının yerine geçerli, etkisiz bir Python satırı koy.
            source = re.sub(r"(?m)^([ \t]*)[%!].*$", r"\1pass", source)
            for node in ast.walk(ast.parse(source, f"{path.name} hücre {i}")):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in ("src", "experiments", "realis"):
                        missing = {a.name for a in node.names} - exports(node.module)
                        assert not missing, f"{path.name} hücre {i}: {node.module} içinde eksik adlar: {missing}"
                        checked += 1
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in ("src", "experiments", "realis"):
                            exports(alias.name)
                            checked += 1
    assert checked > 0
