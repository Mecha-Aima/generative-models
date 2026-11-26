import json
from pathlib import Path

scripts = {"part_a_mae": "mae.py", "part_b_vae": "vae.py", "part_c_diffusion": "diffusion.py", "part_d_rag": "rag.py"}

for part, script in scripts.items():
    notebooks = list(Path(part).glob("*.ipynb"))
    if not notebooks:
        continue
    code = Path(part, script).read_text().strip()
    cells = ["".join(c["source"]).strip() for c in json.loads(notebooks[0].read_text())["cells"]]
    assert code in cells, f"{part}: no notebook cell matches {script}"
    print(part, "in sync")
