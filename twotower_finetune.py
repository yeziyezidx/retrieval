import addict
from abc import ABC, abstractmethod
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast as BertTokenizer, BertConfig, BertModel
from transformers.utils import strtobool

from typing import Dict, Any, List

# Set SIM_WORLD_SIZE env var to simulate multiple ranks
_SIM_WORLD_SIZE = 2 # Set to 2 for a clear demonstration

def get_dist_setting(simulate_world_size: int = None):
    """
    Simulated (rank, local_rank, world_size, local_world_size).
    Rank is 0 (we're the single process), world_size is controlled by SIM_WORLD_SIZE or argument.
    """
    ws = _SIM_WORLD_SIZE if simulate_world_size is None else int(simulate_world_size)
    return 0, 0, ws, ws

def gather_tensors_for_simulation(local_tensor: torch.Tensor, world_size: int) -> List[torch.Tensor]:
    """
    Simulates a distributed all_gather operation by duplicating the local_tensor.
    In a real scenario, this would gather unique tensors from each GPU.
    For this simulation, we replicate the provided local_tensor world_size times.
    """
    expanded = local_tensor.unsqueeze(0).expand(world_size, *local_tensor.shape).clone()
    return expanded

def _parse_multi_negative_sentences(sentences, labels, hard_negatives=None):
    split_indices = torch.nonzero(labels, as_tuple=False).squeeze().tolist()
    if isinstance(split_indices, int):
        split_indices = [split_indices]
    split_indices.append(len(labels))
    split_indices = np.array(split_indices) + np.array(list(range(len(split_indices))))
    split_tensors = []

    for i in range(len(split_indices) - 1):
        start = split_indices[i]
        end = split_indices[i + 1]
        split_part = sentences[start:end]
        if hard_negatives is not None:
            negatives = len(split_part) - 2
            assert negatives >= 0, "Each sample must have at least a query and a positive doc."
            if negatives > hard_negatives:
                split_part = split_part[:hard_negatives + 2]
            elif negatives < hard_negatives:
                num_to_add = hard_negatives - negatives
                # sample from existing negatives (indices > 0)
                existing_negs = list(range(1, len(split_part) - 1))
                if not existing_negs: # If only query and positive, can't sample negatives
                    continue
                selected_indices = np.random.choice(existing_negs, size=num_to_add, replace=True)
                split_part = torch.cat((split_part, split_part[selected_indices]), dim=0)
        split_tensors.append(split_part)
    return split_tensors

def infonce_loss(sentences , labels, **kwargs) -> torch.Tensor:
    """
    Calculates the InfoNCE loss, with cross-batch negative support via simulation.
    The incoming 'sentences' and 'labels' are treated as a LOCAL batch for one GPU.
    """
    temperature = float(kwargs.get('INFONCE_TEMPERATURE', '0.1'))
    use_batch = strtobool(str(kwargs.get('INFONCE_USE_BATCH', True)))
    hard_negatives = kwargs.get('INFONCE_HARD_NEGATIVES', None)
    infonce_mask_fake_negative = strtobool(str(kwargs.get('INFONCE_MASK_FAKE_NEGATIVE', False)))
    fake_neg_margin = float(kwargs.get('INFONCE_FAKE_NEG_MARGIN', '0.1'))
    infonce_include_qq = strtobool(str(kwargs.get('INFONCE_INCLUDE_QQ', False)))
    infonce_include_dd = strtobool(str(kwargs.get('INFONCE_INCLUDE_DD', False)))
    if hard_negatives is not None:
        hard_negatives = int(hard_negatives)

    rank, _, world_size, _ = get_dist_setting()

    # The incoming `sentences` is a local batch. We simulate a distributed gather
    # to include cross-batch negatives.
    if world_size > 1 and use_batch:
        # 1. Simulate `all_gather` to get data from all GPUs.
        all_sentences = gather_tensors_for_simulation(sentences, world_size)
        all_labels = gather_tensors_for_simulation(labels, world_size)

        # 2. Construct the global batch. Only the tensor from the current rank
        #    should have a gradient. Others must be detached.
        global_sentences_list = []
        global_labels_list = []
        for i in range(world_size):
            if i == rank:
                global_sentences_list.append(all_sentences[i])
                
            else:
                global_sentences_list.append(all_sentences[i].detach())

            global_labels_list.append(all_labels[i])

        # 3. Concatenate to form the final global batch for loss calculation.
        sentences = torch.cat(global_sentences_list, dim=0)
        labels = torch.cat(global_labels_list, dim=0)
        labels = [tensor.to(sentences.device) for tensor in labels]
        labels = torch.stack(labels, dim=0)
     # split tensors into single sample
    # for example: batch_size=2 with tensor anchor(1)+positive(1)+negatives(3) + anchor(1)+positive(1)+negatives(2)
    # labels will be [1,0,0,0,1,0,0], meaning 1 positive, 3 negatives, 1 positive, 2 negatives
    split_tensors = _parse_multi_negative_sentences(sentences, labels, hard_negatives)
    if not split_tensors:
        return torch.tensor(0.0, device=sentences.device, requires_grad=True)

    loss = 0
    can_batched = hard_negatives is not None
    if hard_negatives is None and len(set([s.shape[0] for s in split_tensors])) == 1:
        can_batched = True

    if not use_batch:
        # Loss calculation within each sample (no cross-batch negatives)
        if can_batched:
            # negative numbers are equal
            # [B, neg+2, D]
            sentences = torch.stack(split_tensors, dim=0)
            # [B, 1, D] * [B, neg+1, D]
            similarity_matrix = torch.matmul(sentences[:, 0:1], sentences[:, 1:].transpose(1, 2)) / temperature
            # The positive one is the first element
            labels = torch.zeros(len(split_tensors), dtype=torch.int64).to(sentences.device)
            loss = nn.CrossEntropyLoss()(similarity_matrix.squeeze(1), labels)
        else:
            # the negative numbers may be different, use for loop
            for tensor in split_tensors:
                # [D] * [neg+1, D]
                similarity_matrix = torch.matmul(tensor[0], tensor[1:].T) / temperature
                # The positive one is the first element
                labels = torch.tensor(0).to(tensor.device)
                loss += nn.CrossEntropyLoss()(similarity_matrix, labels)
            # avg between all batches in one gpu
            loss /= len(split_tensors)
    else:
        # Loss calculation across the entire global batch
        if can_batched:
            # [B, neg+2, D]
            sentences = torch.stack(split_tensors, dim=0)
            # base q->d similarities (includes own positive and all in-batch documents)
            queries = sentences[:, 0].squeeze(1)  # [B, D]
            docs_all = sentences[:, 1:].reshape(-1, sentences.size(2))  # [B*(neg+1), D]
            qd_matrix = torch.matmul(queries, docs_all.T)  # [B, B*(neg+1)]
            # target indices: start of each group's document block (its positive)
            labels = torch.tensor(range(0,
                                        sentences.size(0) * (sentences.size(1) - 1),
                                        sentences.size(1) - 1)).view(-1).to(sentences.device)

            logits_list = [qd_matrix]

            if infonce_include_qq:
                # q->q similarities; exclude self via -inf on diagonal to avoid accidental positives
                qq_matrix = torch.matmul(queries, queries.T)  # [B, B]
                qq_matrix = qq_matrix.clone()
                qq_matrix.fill_diagonal_(float('-inf'))
                logits_list.append(qq_matrix)

            if infonce_include_dd:
                # d+ -> d (doc-doc) similarities; exclude self-positive column per row
                pos_docs = sentences[:, 1].squeeze(1)  # [B, D]
                dd_matrix = torch.matmul(pos_docs, docs_all.T)  # [B, B*(neg+1)]
                # mask self positive per row: column index = row_idx * (neg+1)
                block = sentences.size(1) - 1  # (neg+1)
                if block > 0:
                    row_idx = torch.arange(dd_matrix.size(0), device=dd_matrix.device)
                    col_idx = row_idx * block
                    dd_matrix[row_idx, col_idx] = float('-inf')
                logits_list.append(dd_matrix)

            if infonce_mask_fake_negative:
                # thresholds derived from positive q->d scores per row
                row_idx = torch.arange(qd_matrix.size(0), device=qd_matrix.device)
                pos_scores = qd_matrix[row_idx, labels]
                thresholds = pos_scores.view(-1, 1).detach() + fake_neg_margin

                # qd block mask
                qd_block = qd_matrix.clone()
                qd_mask = qd_block > thresholds
                qd_block[qd_mask] = float('-inf')

                components = [qd_block]

                # qq block mask (if present)
                if infonce_include_qq:
                    qq_block = qq_matrix.clone()
                    qq_mask = qq_block > thresholds
                    qq_block[qq_mask] = float('-inf')
                    # diagonal already masked unconditionally at construction time
                    components.append(qq_block)

                # dd block (if present): self-positive column already masked unconditionally
                if infonce_include_dd:
                    # align with Qwen3-Embedding, no threshold masking for d-d
                    components.append(dd_matrix)

                similarity_matrix = torch.cat(components, dim=1)
            else:
                # concatenate all components without masking
                similarity_matrix = torch.cat(logits_list, dim=1)
            # temperature scaling and CE
            similarity_matrix = similarity_matrix / temperature
            loss = nn.CrossEntropyLoss()(similarity_matrix, labels)
        else:
            all_tensors = []
            for tensor in split_tensors:
                all_tensors.append(tensor[1:])
            # cat all neg+1 tensors
            sentences = torch.cat(all_tensors, dim=0)
            # prepare query anchors list if q-q is included
            if infonce_include_qq:
                queries_all = torch.stack([t[0] for t in split_tensors], dim=0)  # [B, D]
            length = 0
            for idx, tensor in enumerate(split_tensors):
                # [D] * [B*(neg+1), D], neg numbers are different
                qd_vec = torch.matmul(tensor[0], sentences.T)
                target = torch.tensor(length).to(tensor.device)
                logits_parts = []

                # compute threshold from positive q->d score
                threshold = (qd_vec[target].detach() + fake_neg_margin)

                # qd part with masking
                if infonce_mask_fake_negative:
                    qd_masked = torch.where(qd_vec > threshold, torch.tensor(float('-inf'), device=qd_vec.device),
                                            qd_vec)
                else:
                    qd_masked = qd_vec
                logits_parts.append(qd_masked)

                # qq part
                if infonce_include_qq:
                    qq_vec = torch.matmul(tensor[0], queries_all.T)  # [B]
                    # exclude self
                    qq_vec = qq_vec.clone()
                    qq_vec[idx] = float('-inf')
                    if infonce_mask_fake_negative:
                        qq_vec = torch.where(qq_vec > threshold, torch.tensor(float('-inf'), device=qq_vec.device),
                                             qq_vec)
                    logits_parts.append(qq_vec)

                # dd part
                if infonce_include_dd:
                    dd_vec = torch.matmul(tensor[1], sentences.T)  # [B*(neg+1)]
                    # mask self positive column for this row only (no threshold masking for d-d)
                    block = split_tensors[idx].size(0) - 1  # (neg+1) for this group
                    dd_vec[length] = float('-inf')
                    logits_parts.append(dd_vec)

                logits_row = torch.cat(logits_parts, dim=-1)
                logits_row = logits_row / temperature
                loss += nn.CrossEntropyLoss()(logits_row.unsqueeze(0), target.unsqueeze(0))
                # next positive is neg+1
                length += tensor.size(0) - 1
            loss /= len(split_tensors)
    return loss

class RetrievalDataset(Dataset):
    def __init__(self, data_path, doc_pool, num_hard_negatives=2):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.retrieval_data = json.load(f)
        self.doc_pool = doc_pool
        self.num_hard_negatives = num_hard_negatives
        self.doc_pool_ids = list(doc_pool.keys())
    def __len__(self):
        return len(self.retrieval_data)
    def __getitem__(self, idx):
        item = self.retrieval_data[idx]
        positive_doc_id = item["positive_doc_id"]
        hard_negative_doc_ids = item.get("hard_negative_doc_ids", [])
        hard_negative_doc_ids = [doc_id for doc_id in hard_negative_doc_ids if doc_id != positive_doc_id]
        hard_negative_docs = [self.doc_pool[doc_id] for doc_id in hard_negative_doc_ids]
        if self.num_hard_negatives > 0:
            if len(hard_negative_docs) > self.num_hard_negatives:
                indices = np.random.choice(len(hard_negative_docs), self.num_hard_negatives, replace=False)
                hard_negative_docs = [hard_negative_docs[i] for i in indices]
            elif len(hard_negative_docs) < self.num_hard_negatives:
                num_to_add = self.num_hard_negatives - len(hard_negative_docs)
                # Pad with random documents from the pool if not enough hard negatives
                potential_neg_ids = [doc_id for doc_id in self.doc_pool_ids if doc_id != positive_doc_id and doc_id not in hard_negative_doc_ids]
                random_neg_ids = np.random.choice(potential_neg_ids, size=num_to_add, replace=True).tolist()
                hard_negative_docs.extend([self.doc_pool[doc_id] for doc_id in random_neg_ids])
        return {"query": item["query"], "positive_doc": self.doc_pool[positive_doc_id], "hard_negative_docs": hard_negative_docs}

class DataCollatorForTwoTower:
    def __init__(self, tokenizer, max_query_len=32, max_doc_len=128):
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len
        self.max_doc_len = max_doc_len
    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, Any]:
        queries = [ins["query"] for ins in instances]
        positive_docs = [ins["positive_doc"] for ins in instances]
        hard_negative_docs = [doc for ins in instances for doc in ins["hard_negative_docs"]]
        query_batch = self.tokenizer(queries, padding=True, truncation=True, max_length=self.max_query_len, return_tensors="pt")
        positive_doc_batch = self.tokenizer(positive_docs, padding=True, truncation=True, max_length=self.max_doc_len, return_tensors="pt")
        hard_negative_doc_batch = self.tokenizer(hard_negative_docs, padding=True, truncation=True, max_length=self.max_doc_len, return_tensors="pt")
        return {"query_batch": query_batch, "positive_doc_batch": positive_doc_batch, "hard_negative_doc_batch": hard_negative_doc_batch}

class TwoTowerModel(nn.Module):
    def __init__(self, params: dict, config: BertConfig):
        super().__init__()
        self.query_encoder = BertModel(config)
        self.doc_encoder = BertModel(config)
        self.temperature = params.get("temperature", 0.05)
    def _get_embedding(self, encoder, batch):
        outputs = encoder(**batch, return_dict=True)
        return outputs.last_hidden_state[:, 0, :]
    def model_forward(self, source_batch: dict, source_name: str) -> dict:
        q_embeds = self._get_embedding(self.query_encoder, source_batch["query_batch"])
        p_embeds = self._get_embedding(self.doc_encoder, source_batch["positive_doc_batch"])
        h_embeds = self._get_embedding(self.doc_encoder, source_batch["hard_negative_doc_batch"])
        # For simplicity in the main model, we just return embeddings.
        # The complex loss preparation is handled outside or in the trainer.
        return {"q_embeds": q_embeds, "p_embeds": p_embeds, "h_embeds": h_embeds}

if __name__ == "__main__":
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    doc_pool_path = 'data/doc_pool.json'
    retrieval_data_path = 'data/retrieval_data.json'
    try:
        with open(doc_pool_path, 'r', encoding='utf-8') as f: doc_pool = json.load(f)
    except FileNotFoundError:
        print(f"Error: {doc_pool_path} not found."); exit()
    try:
        with open(retrieval_data_path, 'r', encoding='utf-8') as f: pass
    except FileNotFoundError:
        print(f"Error: {retrieval_data_path} not found."); exit()

    bert_config_dict = {"hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 256}
    bert_config = BertConfig(**bert_config_dict)
    model_params = {"temperature": 0.05}

    # batch_size is now the PER_GPU batch size.
    # Global batch size will be batch_size * world_size.
    per_gpu_batch_size = 4
    num_hard_negatives = 2
    dataset = RetrievalDataset(data_path=retrieval_data_path, doc_pool=doc_pool, num_hard_negatives=num_hard_negatives)
    collator = DataCollatorForTwoTower(tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=per_gpu_batch_size, collate_fn=collator, shuffle=True)

    model = TwoTowerModel(params=model_params, config=bert_config)
    model.train()
    print("="*30 + "\nTwo-Tower Retrieval Model Initialized\n" + "="*30)

    if len(dataset) == 0:
        print("Dataset is empty. Exiting."); exit()
    batch = next(iter(dataloader))

    # --- DEMO OF THE REFACTORED infonce_loss ---
    print(f"\n--- Testing refactored infonce_loss ---")
    rank, _, world_size, _ = get_dist_setting()
    print(f"Simulating with world_size = {world_size}, local_batch_size = {per_gpu_batch_size}")

    # 1. Get embeddings from the model (as a real trainer would)
    embeds = model.model_forward(batch, "train")
    q_embeds = embeds['q_embeds']
    p_embeds = embeds['p_embeds']
    # Reshape hard negatives to associate them with their query
    h_embeds = embeds['h_embeds'].view(per_gpu_batch_size, num_hard_negatives, -1)

    # 2. Prepare the `sentences` and `labels` tensors in the specific flat
    #    format that `infonce_loss` expects.
    sentences = torch.cat([
        q_embeds.unsqueeze(1),  # (batch_size, 1, embed_dim)
        p_embeds.unsqueeze(1),  # (batch_size, 1, embed_dim)
        h_embeds               # (batch_size, num_hard_neg, embed_dim)
    ], dim=1)  # (batch_size, 1 + 1 + num_hard_neg, embed_dim
    
    labels = torch.zeros((per_gpu_batch_size, sentences.size(1) - 1), dtype=torch.long)
    labels[:, 0] = 1  # 1st position is positive
    labels = labels.view(-1)  # Flatten to (batch_size * (1 + num_hard_neg))
    sentences = sentences.view(-1, sentences.size(2))  # Flatten to (batch_size * (1 + num_hard_neg), embed_dim)

    print(f"Shape of local 'sentences' batch going into loss fn: {sentences.shape}")

    global_batch_size = per_gpu_batch_size * world_size
    expected_global_shape = (sentences.shape[0] * world_size, sentences.shape[-1])
    print(f"Expected global 'sentences' shape after gather: {expected_global_shape}")

    # 3. Call the loss function

    loss = infonce_loss(
        sentences,
        labels,
        INFONCE_HARD_NEGATIVES=str(num_hard_negatives),
        INFONCE_USE_BATCH="True",
        INFONCE_INCLUDE_QQ="True",
        INFONCE_INCLUDE_DD="True"
    )
    print(f"\nUse CROSS Batch infonce_loss calculated successfully!")
    print(f" -> Simulated Global InfoNCE Loss: {loss.item():.4f}")


    loss = infonce_loss(
        sentences,
        labels,
        INFONCE_HARD_NEGATIVES=str(num_hard_negatives),
        INFONCE_USE_BATCH="False",
        INFONCE_INCLUDE_QQ="False",
        INFONCE_INCLUDE_DD="False"
    ) #no include qq/dd
    print(f"\nUse Local Batch and Local Hard Negative infonce_loss calculated successfully!")
    print(f" -> Local InfoNCE Loss: {loss.item():.4f}")
