import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


def SMILE2ECFP(smile, morgan_feature_dim=1024):
    """Convert one SMILES string to a Morgan (ECFP4) bit vector."""
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smile}")

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol, 2, nBits=morgan_feature_dim
    ).ToBitString()

    # Convert the bit string into a list of 0/1 integers.
    return list(map(int, list(fp)))


def main():
    parser = argparse.ArgumentParser(
        description="Save each molecule's Morgan fingerprint as an individual .npy file."
    )
    parser.add_argument(
        "--input",
        default="kiba_drug.csv",
        help="Input CSV file (default: kiba_drug.csv)"
    )
    parser.add_argument(
        "--output_dir",
        default="smiles_index",
        help="Output directory (default: smiles_index)"
    )
    parser.add_argument(
        "--n_bits",
        type=int,
        default=1024,
        help="Morgan fingerprint length (default: 1024)"
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    required_columns = {"SMILES_index", "SMILES"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

    if df["SMILES_index"].duplicated().any():
        duplicated = df.loc[
            df["SMILES_index"].duplicated(), "SMILES_index"
        ].tolist()
        raise ValueError(f"Duplicated SMILES_index values: {duplicated[:10]}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for row_number, row in df.iterrows():
        index = row["SMILES_index"]
        smile = str(row["SMILES"])

        try:
            fingerprint = SMILE2ECFP(
                smile, morgan_feature_dim=args.n_bits
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed at CSV row {row_number}, SMILES_index={index}: {exc}"
            ) from exc

        # Save one fingerprint per molecule, named by SMILES_index.
        output_path = output_dir / f"{index}.npy"
        np.save(output_path, np.asarray(fingerprint, dtype=np.uint8))

    print(f"Number of molecules processed: {len(df)}")
    print(f"Fingerprint dimension: {args.n_bits}")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Number of .npy files: {len(list(output_dir.glob('*.npy')))}")


if __name__ == "__main__":
    main()
