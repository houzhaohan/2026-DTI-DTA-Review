import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import pickle
from preprocessing.compound import *


# 20 standard amino acids + X (unknown/non-standard residue).
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
ONEHOT_DIM = len(AMINO_ACIDS)


def protein_one_hot(sequence):
    """Encode a raw protein sequence as a float32 array of shape (L, 21)."""
    if not isinstance(sequence, str):
        raise ValueError(f"Invalid protein sequence: {sequence!r}")
    sequence = "".join(sequence.split()).upper()
    if not sequence:
        raise ValueError("Empty protein sequence")
    indices = np.fromiter(
        (AA_TO_IDX.get(aa, AA_TO_IDX["X"]) for aa in sequence),
        dtype=np.int64, count=len(sequence)
    )
    feature = np.zeros((len(sequence), ONEHOT_DIM), dtype=np.float32)
    feature[np.arange(len(sequence)), indices] = 1.0
    return feature


class CPIDataset(Dataset):


    def __init__(self, file_path, compound_data_path, protein_data_path=None):

        self.raw_data = pd.read_csv(file_path)
        #smiles_to_remove = ["[Cl-].[K+]", "Br.Br.Br.Br.Br.Br.Br.Br.Br.Br.Br.[Br-].[Ta].[Ta].[Ta].[Ta].[Ta].[Ta+]"]
        #self.raw_data = self.raw_data[~self.raw_data['SMILES'].isin(smiles_to_remove)]
        
        self.smiles_values = self.raw_data['SMILES'].values
        self.sequence_values = self.raw_data['Protein'].values
        self.compound_data_path =  compound_data_path
        self.protein_data_path = protein_data_path

        self.label_values = self.raw_data['Y'].values#.astype(int)
        #print(self.label_values)
        self.prot_id = (self.raw_data['Protein_index'].values
                        if 'Protein_index' in self.raw_data.columns else None)

        with open(f'{self.compound_data_path}/mol_dict.pkl', 'rb') as file:
            self.loaded_dict = pickle.load(file)
        #print(self.loaded_dict)
   

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, idx):
        smiles = self.smiles_values[idx]
        label = self.label_values[idx]

        compound_node_features, compound_adj_matrix = get_mol_features(smiles)
        smiles_embedding = self.loaded_dict[smiles]

        protein_seq_embedding = protein_one_hot(self.sequence_values[idx])
        #print(label)
        

        return {
            'COMPOUND_NODE_FEAT': compound_node_features,
            'COMPOUND_ADJ': compound_adj_matrix,
            'COMPOUND_EMBEDDING': smiles_embedding,
            'PROTEIN_EMBEDDING': protein_seq_embedding,
            # 'PROTEIN_CONTACT_MAP':contact_map,
            'LABEL': label,
        }

    def collate_fn(self, batch):

        batch_size = len(batch)

        compound_node_nums = [item['COMPOUND_NODE_FEAT'].shape[0] for item in batch]
        compound_smiles_nums = [item['COMPOUND_EMBEDDING'].shape[0] for item in batch]
        protein_node_nums = [item['PROTEIN_EMBEDDING'].shape[0] for item in batch]
     
        max_compound_len = max(compound_node_nums)
        max_protein_len = max(protein_node_nums)
        max_smiles_len = max(compound_smiles_nums)

        compound_node_features = torch.zeros((batch_size, max_compound_len, batch[0]['COMPOUND_NODE_FEAT'].shape[1]))
        compound_adj_matrix = torch.zeros((batch_size, max_compound_len, max_compound_len))
        compound_embedding = torch.zeros((batch_size, max_smiles_len, batch[0]['COMPOUND_EMBEDDING'].shape[1]))
        protein_seq_embedding = torch.zeros((batch_size, max_protein_len, batch[0]['PROTEIN_EMBEDDING'].shape[1]))
        # protein_contact_map = torch.zeros((batch_size, max_protein_len, max_protein_len))



        labels, seqs = list(), list()
        for i, item in enumerate(batch):
            v = item['COMPOUND_NODE_FEAT']
            compound_node_features[i, :v.shape[0], :] = torch.FloatTensor(v)
            v = item['COMPOUND_ADJ']
            compound_adj_matrix[i, :v.shape[0], :v.shape[0]] = torch.FloatTensor(v)

            v = item['COMPOUND_EMBEDDING']
            compound_embedding[i, :v.shape[0], :] = torch.FloatTensor(v)

            # v = item['PROTEIN_CONTACT_MAP']
            # protein_contact_map[i, :v.shape[0], :v.shape[0]] = torch.FloatTensor(v)

            v = item['PROTEIN_EMBEDDING']
            protein_seq_embedding[i, :v.shape[0], :] = torch.FloatTensor(v)

            labels.append(item['LABEL'])


        compound_node_nums = torch.LongTensor(compound_node_nums)
        compound_smiles_length = torch.LongTensor(compound_smiles_nums)
        protein_node_nums = torch.LongTensor(protein_node_nums)
        labels = torch.tensor(labels).type(torch.float32)

        return {
            'COMPOUND_NODE_FEAT': compound_node_features,
            'COMPOUND_ADJ': compound_adj_matrix,
            'COMPOUND_NODE_NUM': compound_node_nums,
            'COMPOUND_SMILES_LENGTH': compound_smiles_length,
            'COMPOUND_EMBEDDING': compound_embedding,
            # 'PROTEIN_CONTACT_MAP':protein_contact_map,
            'PROTEIN_EMBEDDING': protein_seq_embedding,
            'PROTEIN_NODE_NUM': protein_node_nums,
            'LABEL': labels,
        }



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check one-hot dataset shapes")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--compound", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    dataset = CPIDataset(args.csv, args.compound)
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        collate_fn=dataset.collate_fn,
                        shuffle=False, num_workers=0)
    batch = next(iter(loader))
    for key, value in batch.items():
        print(key, tuple(value.shape))
    assert batch["PROTEIN_EMBEDDING"].shape[-1] == ONEHOT_DIM
    print("Protein lengths:", batch["PROTEIN_NODE_NUM"].tolist())
