from pathlib import Path
import py_compile

root = Path(__file__).resolve().parent
for file in root.rglob("*.py"):
    if ".venv" in file.parts:
        continue
    py_compile.compile(str(file), doraise=True)
print("ACI validation OK")
