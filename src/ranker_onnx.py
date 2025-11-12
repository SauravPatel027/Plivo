from typing import List, Tuple
import numpy as np

from src.utils import extract_emails, extract_numbers

# Optional imports guarded to allow partial environments
try:
    import onnxruntime as ort  # type: ignore
except Exception:
    ort = None

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM
except Exception:
    torch = None
    AutoTokenizer = None
    AutoModelForMaskedLM = None

class PseudoLikelihoodRanker:
    def __init__(self, model_name: str = "distilbert-base-uncased", onnx_path: str = None, device: str = "cpu", max_length: int = 64):
        self.max_length = max_length
        self.model_name = model_name
        self.onnx = None
        self.torch_model = None
        self.device = device
        self.tokenizer = None
        if onnx_path and ort is not None:
            self._init_onnx(onnx_path)
        elif AutoTokenizer is not None and AutoModelForMaskedLM is not None:
            self._init_torch()
        else:
            raise RuntimeError("Neither onnxruntime nor transformers/torch are available. Please install requirements.")

    def _init_onnx(self, onnx_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        self.onnx = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=['CPUExecutionProvider'])

    def _init_torch(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.torch_model = AutoModelForMaskedLM.from_pretrained(self.model_name)
        self.torch_model.eval()
        self.torch_model.to(self.device)

    def _batch_mask_positions(self, input_ids: np.ndarray, attn: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Create a batch of masked sequences, one for each non-[CLS]/[SEP] position
        mask_id = self.tokenizer.mask_token_id
        seq = input_ids[0]
        L = int(attn[0].sum())
        positions = list(range(1, max(L - 1, 1)))
        if not positions:
            return np.zeros((0, seq.shape[0]), dtype=np.int64), np.zeros((0, seq.shape[0]), dtype=np.int64), np.array([], dtype=np.int64)
        batch = np.repeat(seq[None, :], len(positions), axis=0)
        for i, pos in enumerate(positions):
            batch[i, pos] = mask_id
        batch_attn = np.repeat(attn, len(positions), axis=0)
        return batch, batch_attn, np.array(positions, dtype=np.int64)

    def _score_with_onnx(self, text: str) -> float:
        toks = self.tokenizer(text, return_tensors="np", truncation=True, max_length=self.max_length)
        input_ids = toks["input_ids"]
        attn = toks["attention_mask"]
        batch, batch_attn, positions = self._batch_mask_positions(input_ids, attn)
        if positions.size == 0:
            return 0.0
        ort_inputs = {
            "input_ids": batch.astype(np.int64),
            "attention_mask": batch_attn.astype(np.int64)
        }
        logits = self.onnx.run(None, ort_inputs)[0]  # [B, L, V]
        orig = np.repeat(input_ids, len(positions), axis=0)
        rows = np.arange(len(positions))
        cols = positions
        token_ids = orig[rows, cols]
        logits_pos = logits[rows, cols, :]
        m = logits_pos.max(axis=1, keepdims=True)
        log_probs = logits_pos - m - np.log(np.exp(logits_pos - m).sum(axis=1, keepdims=True))
        picked = log_probs[np.arange(len(rows)), token_ids]
        return float(picked.sum())

    def _score_with_torch(self, text: str) -> float:
        import torch
        toks = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_length).to(self.device)
        input_ids = toks["input_ids"]
        attn = toks["attention_mask"]
        # batch mask
        seq = input_ids[0]
        L = int(attn.sum())
        positions = list(range(1, L-1))
        batch = seq.unsqueeze(0).repeat(len(positions), 1)
        for i, pos in enumerate(positions):
            batch[i, pos] = self.tokenizer.mask_token_id
        batch_attn = attn.repeat(len(positions), 1)
        with torch.no_grad():
            out = self.torch_model(input_ids=batch, attention_mask=batch_attn).logits  # [B, L, V]
            orig = seq.unsqueeze(0).repeat(len(positions), 1)
            rows = torch.arange(len(positions))
            cols = torch.tensor(positions)
            token_ids = orig[rows, cols]
            logits_pos = out[rows, cols, :]
            log_probs = logits_pos.log_softmax(dim=-1)
            picked = log_probs[torch.arange(len(rows)), token_ids]
        return float(picked.sum().item())

    def score(self, sentences: List[str]) -> List[float]:
        return [self._score_with_onnx(s) if self.onnx is not None else self._score_with_torch(s) for s in sentences]

    def _select_structural_winner(self, candidates: List[str]):
        if not candidates:
            return None
        email_counts = [len(extract_emails(c)) for c in candidates]
        max_email = max(email_counts)
        if max_email > 0 and email_counts.count(max_email) == 1:
            return candidates[email_counts.index(max_email)]
        number_counts = [len(extract_numbers(c)) for c in candidates]
        max_num = max(number_counts)
        if max_num > 0 and number_counts.count(max_num) == 1:
            return candidates[number_counts.index(max_num)]
        return None

    def _prefer_rules_candidate(self, candidates: List[str]):
        if not candidates:
            return None
        first = candidates[0]
        if len(extract_emails(first)) > 0:
            return first
        if len(extract_numbers(first)) > 0:
            return first
        if '₹' in first:
            return first
        return None

    def choose_best(self, candidates: List[str]) -> str:
        if not candidates:
            return ""
        structural = self._select_structural_winner(candidates)
        if structural:
            return structural
        preferred = self._prefer_rules_candidate(candidates)
        if preferred:
            return preferred
        if len(candidates) == 1:
            return candidates[0]
        scores = self.score(candidates)
        i = int(np.argmax(scores))
        return candidates[i]
