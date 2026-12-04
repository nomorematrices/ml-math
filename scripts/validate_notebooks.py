"""Validate the indexed lesson files and notebook structure without executing code."""

import ast
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = ("Mục tiêu", "Bài tập", "Tổng kết")


def validate_repository(root: Path = ROOT) -> list[str]:
    """Return structural errors for the curriculum and its notebooks."""
    chapters_root = root / "chapters"
    chapters = sorted(path for path in chapters_root.iterdir() if path.is_dir())
    if not chapters:
        return [f"No chapter directories found under {chapters_root}"]

    errors: list[str] = []
    expected_notebooks: set[Path] = set()

    for chapter in chapters:
        index = chapter / "README.md"
        if not index.is_file():
            errors.append(f"{index}: missing chapter index")
            continue

        index_text = index.read_text(encoding="utf-8")
        indexed_lessons = re.findall(r"`(lesson-[^`]+)`", index_text)
        actual_lessons = sorted(path.name for path in chapter.glob("lesson-*") if path.is_dir())
        if len(indexed_lessons) != len(set(indexed_lessons)):
            errors.append(f"{index}: duplicate lesson directory in index")
        if set(indexed_lessons) != set(actual_lessons):
            missing_from_index = sorted(set(actual_lessons) - set(indexed_lessons))
            missing_from_disk = sorted(set(indexed_lessons) - set(actual_lessons))
            errors.append(
                f"{index}: lesson index mismatch; missing from index={missing_from_index}, "
                f"missing from disk={missing_from_disk}"
            )

        for lesson_name in actual_lessons:
            lesson = chapter / lesson_name
            notes = lesson / "notes.md"
            notebook = lesson / "practice.ipynb"
            if not notes.is_file():
                errors.append(f"{notes}: missing lesson notes")
            if not notebook.is_file():
                errors.append(f"{notebook}: missing practice notebook")
            else:
                expected_notebooks.add(notebook.resolve())

        appendices = sorted(path for path in (chapter / "appendices").glob("*") if path.is_dir())
        for appendix in appendices:
            notes = appendix / "notes.md"
            notebook = appendix / "practice.ipynb"
            relative_path = appendix.relative_to(chapter).as_posix()
            if relative_path not in index_text:
                errors.append(f"{index}: appendix {relative_path} is not linked from the index")
            if not notes.is_file():
                errors.append(f"{notes}: missing appendix notes")
            if not notebook.is_file():
                errors.append(f"{notebook}: missing appendix notebook")
            else:
                expected_notebooks.add(notebook.resolve())

    discovered_notebooks = {path.resolve() for path in chapters_root.rglob("practice.ipynb")}
    for path in sorted(discovered_notebooks - expected_notebooks):
        errors.append(f"{path}: notebook is not inside an indexed lesson or appendix")

    for path in sorted(expected_notebooks & discovered_notebooks):
        errors.extend(_validate_notebook(path))

    return errors


def _validate_notebook(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"{path}: invalid notebook JSON: {error}"]

    if data.get("nbformat") != 4:
        errors.append(f"{path}: expected nbformat 4, got {data.get('nbformat')}")
    if "kernelspec" not in data.get("metadata", {}):
        errors.append(f"{path}: missing kernelspec metadata")

    cells = data.get("cells")
    if not isinstance(cells, list):
        return errors + [f"{path}: cells must be a list"]

    markdown: list[str] = []
    code_cells = 0
    cell_ids: set[str] = set()
    for index, cell in enumerate(cells):
        cell_id = cell.get("id")
        if not isinstance(cell_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) is None:
            errors.append(f"{path}: cell {index} has a missing or invalid ID")
        elif cell_id in cell_ids:
            errors.append(f"{path}: duplicate cell ID {cell_id!r}")
        else:
            cell_ids.add(cell_id)
        cell_type = cell.get("cell_type")
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        if not isinstance(source, str):
            errors.append(f"{path}: cell {index} source must be text or a list of text")
            continue
        if cell_type == "markdown":
            markdown.append(source)
        elif cell_type == "code":
            code_cells += 1
            if cell.get("execution_count") is not None or cell.get("outputs", []) != []:
                errors.append(f"{path}: cell {index} contains saved execution state")
            try:
                ast.parse(source)
            except SyntaxError as error:
                errors.append(f"{path}: Python syntax error in cell {index}: {error}")
        else:
            errors.append(f"{path}: cell {index} has unsupported type {cell_type!r}")

    markdown_text = "\n".join(markdown)
    headings = {
        heading
        for line in markdown_text.splitlines()
        if line.startswith("#")
        for heading in REQUIRED_SECTIONS
        if line.lstrip("# ").startswith(heading)
    }
    missing_sections = sorted(set(REQUIRED_SECTIONS) - headings)
    if missing_sections:
        errors.append(f"{path}: missing Markdown sections {missing_sections}")
    if code_cells == 0:
        errors.append(f"{path}: notebook has no code cells")
    return errors


def main() -> None:
    errors = validate_repository()
    if errors:
        raise SystemExit("Notebook validation failed:\n- " + "\n- ".join(errors))
    notebooks = sorted((ROOT / "chapters").rglob("practice.ipynb"))
    lessons = sum(1 for path in (ROOT / "chapters").glob("*/lesson-*") if path.is_dir())
    print(f"Validated {lessons} indexed lessons and {len(notebooks)} practice notebooks.")


if __name__ == "__main__":
    main()
