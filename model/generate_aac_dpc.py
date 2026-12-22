import argparse
import csv
from pathlib import Path

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def extract_aac_dpc(sequence):
    """Return a 420-dimensional float32 vector: AAC (20) + DPC (400)."""
    sequence = sequence.strip().upper()
    if not sequence:
        raise ValueError("Empty protein sequence")
    invalid = set(sequence) - set(AMINO_ACIDS)
    if invalid:
        raise ValueError(f"Non-standard amino acids: {sorted(invalid)}")

    indices = np.array([AA_TO_INDEX[aa] for aa in sequence], dtype=np.int64)
    length = len(indices)

    # AAC: frequency of each amino acid.
    aac = np.bincount(indices, minlength=20) / length

    # DPC: frequency of each overlapping adjacent amino-acid pair.
    # Pair (i, j) is stored at position i * 20 + j.
    if length > 1:
        pair_indices = indices[:-1] * 20 + indices[1:]
        dpc = np.bincount(pair_indices, minlength=400) / (length - 1)
    else:
        dpc = np.zeros(400, dtype=np.float64)

    return np.concatenate((aac, dpc)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate AAC + DPC protein features.")
    parser.add_argument("--input", default="protein.csv", help="Input CSV file")
    parser.add_argument("--output", default="protein_aac_dpc", help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    seen = set()

    with open(args.input, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"Protein_index", "Protein"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain Protein_index and Protein columns")
        for row in reader:
            protein_id = (row["Protein_index"] or "").strip()
            if not protein_id or protein_id in {".", ".."} or any(c in protein_id for c in '/\\'):
                raise ValueError(f"Invalid Protein_index: {protein_id!r}")
            if protein_id in seen:
                raise ValueError(f"Duplicate Protein_index: {protein_id}")
            try:
                feature = extract_aac_dpc(row["Protein"] or "")
            except ValueError as exc:
                raise ValueError(f"{protein_id}: {exc}") from exc
            np.save(output_dir / f"{protein_id}.npy", feature, allow_pickle=False)
            seen.add(protein_id)

    print(f"Generated {len(seen)} protein feature files.")
    print(f"Feature shape: (420,), dtype: float32")
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
