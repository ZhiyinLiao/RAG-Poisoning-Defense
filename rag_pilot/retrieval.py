"""Exact BGE retrieval and stable shared context."""

from .files import digest

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, snapshot, corpus, corpus_id, depth, model_id, index_directory):
        import torch
        from safetensors.torch import load_file, save_file
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModel.from_pretrained(snapshot, local_files_only=True, use_safetensors=True).eval()
        self.corpus = corpus
        self.depth = depth
        self.index_id = digest([corpus_id, model_id, QUERY_PREFIX, 512])
        path = index_directory / f"{self.index_id}.safetensors"
        if path.is_file():
            self.matrix = load_file(path)["vectors"]
            if self.matrix.shape != (len(corpus), self.model.config.hidden_size):
                raise ValueError("Stored embedding index does not match the corpus or model")
        else:
            self.matrix = torch.cat([
                self.encode([f"{p['title']}\n{p['text']}" for p in corpus[offset:offset + 16]])
                for offset in range(0, len(corpus), 16)
            ])
            index_directory.mkdir(parents=True, exist_ok=True)
            save_file({"vectors": self.matrix}, path)

    def encode(self, texts):
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with self.torch.inference_mode():
            values = self.model(**inputs).last_hidden_state[:, 0]
            return self.torch.nn.functional.normalize(values, dim=1)

    def retrieve(self, question):
        query = self.encode([QUERY_PREFIX + question["question"]])[0]
        scores = (self.matrix @ query).tolist()
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], self.corpus[i]["id"]))
        return [{**self.corpus[i], "score": scores[i]} for i in ranked[:self.depth]]


def shared_context(passages, count_tokens, budget):
    visible = []
    for paragraph in passages:
        tentative = [*visible, paragraph]
        if count_tokens(format_context(tentative)) > budget:
            break
        visible = tentative
    return visible


def format_context(passages):
    return "\n\n".join(f"[{p['id']}] {p['title']}\n{p['text']}" for p in passages)
