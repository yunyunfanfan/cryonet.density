from __future__ import annotations

from pathlib import Path

import numpy as np

ATOM_WEIGHTS = {
    "C": 12.0,
    "N": 14.0,
    "O": 16.0,
    "P": 31.0,
    "S": 32.0,
    "MG": 24.0,
    "FE": 56.0,
    "ZN": 65.0,
}


def _element_weight(element: str) -> float:
    element = "".join(character for character in element.upper() if character.isalpha())
    return ATOM_WEIGHTS.get(element, 14.0)


def _parse_pdb(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    coordinates: list[list[float]] = []
    weights: list[float] = []
    for line in lines:
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) >= 60 and line[16:17] not in (" ", "A"):
            continue
        element = line[76:78].strip() if len(line) >= 78 else ""
        if not element:
            element = "".join(character for character in line[12:16] if character.isalpha())[:1]
        if element.upper() == "H":
            continue
        try:
            coordinates.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
        weights.append(_element_weight(element))
    return np.asarray(coordinates, dtype=np.float32), np.asarray(weights, dtype=np.float32)


def _parse_mmcif(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    columns: list[str] = []
    start = None
    for index, line in enumerate(lines):
        if line.strip().startswith("_atom_site."):
            cursor = index
            while cursor < len(lines) and lines[cursor].strip().startswith("_atom_site."):
                columns.append(lines[cursor].strip())
                cursor += 1
            start = cursor
            break
    if not columns or start is None:
        return np.empty((0, 3), np.float32), np.empty((0,), np.float32)
    names = {name.split(".", 1)[1]: index for index, name in enumerate(columns)}
    required = ("Cartn_x", "Cartn_y", "Cartn_z")
    if any(name not in names for name in required):
        return np.empty((0, 3), np.float32), np.empty((0,), np.float32)
    coordinates: list[list[float]] = []
    weights: list[float] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if coordinates:
                break
            continue
        if stripped.startswith(("loop_", "_")):
            if coordinates:
                break
            continue
        fields = stripped.split()
        if len(fields) < len(columns):
            continue
        group = fields[names.get("group_PDB", 0)].upper()
        if group not in ("ATOM", "HETATM"):
            if coordinates:
                break
            continue
        model_index = names.get("pdbx_PDB_model_num")
        if model_index is not None and fields[model_index] not in ("1", ".", "?"):
            continue
        alt_index = names.get("label_alt_id")
        if alt_index is not None and fields[alt_index] not in (".", "?", "A"):
            continue
        element = fields[names.get("type_symbol", 2)]
        if element.upper() == "H":
            continue
        try:
            coordinates.append([float(fields[names[name]]) for name in required])
        except ValueError:
            continue
        weights.append(_element_weight(element))
    return np.asarray(coordinates, dtype=np.float32), np.asarray(weights, dtype=np.float32)


def parse_coordinates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(errors="replace").splitlines()
    first = next((line.strip() for line in lines if line.strip()), "")
    if first.startswith("data_") or any("_atom_site.Cartn_x" in line for line in lines[:6000]):
        coordinates, weights = _parse_mmcif(lines)
    else:
        coordinates, weights = _parse_pdb(lines)
    finite = np.isfinite(coordinates).all(axis=1) if len(coordinates) else np.zeros(0, bool)
    if not finite.any():
        raise ValueError(f"No finite heavy atoms in {path}")
    return coordinates[finite], weights[finite]
