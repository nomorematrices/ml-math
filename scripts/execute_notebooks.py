"""Execute every practice notebook in a fresh kernel without changing its file."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    notebooks = sorted((ROOT / "chapters").rglob("practice.ipynb"))
    if not notebooks:
        raise SystemExit("No practice notebooks found.")

    source_path = str(ROOT / "src")
    inherited_path = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        path for path in (source_path, inherited_path) if path
    )

    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        kernel = notebook.metadata.get("kernelspec", {}).get("name", "python3")
        client = NotebookClient(
            notebook,
            timeout=120,
            kernel_name=kernel,
            resources={"metadata": {"path": str(ROOT)}},
            allow_errors=False,
        )
        try:
            client.execute()
        except Exception as error:
            raise SystemExit(f"Notebook execution failed: {path}\n{error}") from error
        print(f"Executed {path.relative_to(ROOT)}")

    print(f"Executed {len(notebooks)} practice notebooks successfully.")


if __name__ == "__main__":
    main()
