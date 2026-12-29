import ast
import json
from pathlib import Path


def test_full_scale_notebook_is_valid_and_cuda_guarded():
    path = Path("notebooks/full_scale_research.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell.get("source", [])))

    assert "torch.cuda.is_available()" in code
    assert "'--device', 'cuda'" in code
    assert "scripts/aggregate_research.py" in code
    assert "scripts/build_repeated_seed_report.py" in code
    assert "git', 'clone'" in code
