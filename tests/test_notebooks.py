"""Проверки опубликованных ноутбуков без Jupyter, токена или загрузки весов."""
from base64 import b64decode
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("path", sorted(Path(".").glob("*.ipynb")))
def test_saved_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert cells
    assert [c["execution_count"] for c in cells] == list(range(1, len(cells) + 1))
    outputs = [o for c in cells for o in c["outputs"]]
    assert not any(o["output_type"] == "error" for o in outputs)
    images = [b64decode("".join(o["data"]["image/png"])) for o in outputs
              if "image/png" in o.get("data", {})]
    assert images and all(img.startswith(b"\x89PNG\r\n\x1a\n") for img in images)
    if path.name == "Final.ipynb":
        assert "".join(notebook["cells"][0]["source"]).startswith("# Итоги")
        gallery = {p.read_bytes() for p in Path("reports/current").glob("*.png")}
        assert gallery == set(images)
