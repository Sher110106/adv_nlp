import numpy as np
import nltk

nltk.download('punkt_tab', quiet=True)
nltk.download('punkt', quiet=True)


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class NLIHallucinationDetector:
    def __init__(self, device=None, use_ensemble=True):
        """
        Loads NLI models for hallucination detection.

        Models:
          - cross-encoder/nli-deberta-v3-base  (label order: 0=contradiction, 1=entailment, 2=neutral)
          - roberta-large-mnli                 (label order from config: 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT)
        """
        import torch

        self.use_ensemble = use_ensemble
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.cross_encoder = None
        self.roberta_model = None
        self.roberta_tokenizer = None

        # Load cross-encoder
        try:
            from sentence_transformers.cross_encoder import CrossEncoder
            self.cross_encoder = CrossEncoder(
                "cross-encoder/nli-deberta-v3-base",
                num_labels=3,
                device=self.device,
            )
            print("Loaded cross-encoder/nli-deberta-v3-base")
        except Exception as e:
            print(f"Warning: Could not load cross-encoder/nli-deberta-v3-base: {e}")

        # Load roberta if ensemble
        if use_ensemble:
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-large-mnli")
                self.roberta_model = AutoModelForSequenceClassification.from_pretrained(
                    "roberta-large-mnli"
                ).to(self.device)
                self.roberta_model.eval()
                print("Loaded roberta-large-mnli")
            except Exception as e:
                print(f"Warning: Could not load roberta-large-mnli: {e}")

    def _run_cross_encoder(self, premise: str, hypothesis: str) -> dict:
        """
        Returns scores dict with keys: contradiction, entailment, neutral.
        Cross-encoder label order: 0=contradiction, 1=entailment, 2=neutral
        """
        try:
            raw = self.cross_encoder.predict([(premise, hypothesis)])
            scores = _softmax(np.array(raw[0], dtype=float))
            return {
                "contradiction": float(scores[0]),
                "entailment": float(scores[1]),
                "neutral": float(scores[2]),
            }
        except Exception as e:
            print(f"Cross-encoder inference error: {e}")
            return {"contradiction": 0.0, "entailment": 0.5, "neutral": 0.5}

    def _run_roberta(self, premise: str, hypothesis: str) -> dict:
        """
        Returns scores dict with keys: contradiction, entailment, neutral.
        roberta-large-mnli label order (from config.id2label): 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT
        """
        import torch

        try:
            inputs = self.roberta_tokenizer(
                premise,
                hypothesis,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                logits = self.roberta_model(**inputs).logits[0].cpu().numpy()

            scores = _softmax(logits.astype(float))
            return {
                "contradiction": float(scores[0]),
                "neutral": float(scores[1]),
                "entailment": float(scores[2]),
            }
        except Exception as e:
            print(f"RoBERTa inference error: {e}")
            return {"contradiction": 0.0, "entailment": 0.5, "neutral": 0.5}

    def _ensemble_scores(self, premise: str, hypothesis: str) -> dict:
        """Average scores from available models."""
        results = []

        if self.cross_encoder is not None:
            results.append(self._run_cross_encoder(premise, hypothesis))

        if self.use_ensemble and self.roberta_model is not None:
            results.append(self._run_roberta(premise, hypothesis))

        if not results:
            return {"contradiction": 0.0, "entailment": 0.5, "neutral": 0.5}

        avg = {
            "entailment": np.mean([r["entailment"] for r in results]),
            "contradiction": np.mean([r["contradiction"] for r in results]),
            "neutral": np.mean([r["neutral"] for r in results]),
        }
        return {k: float(v) for k, v in avg.items()}

    def _classify(self, scores: dict) -> str:
        if scores["contradiction"] >= 0.5:
            return "contradicted"
        if scores["entailment"] >= 0.5:
            return "supported"
        return "unsupported"

    def _build_premise(self, query: str, context_chunks: list) -> str:
        joined_context = "\n".join(context_chunks)
        return f"Question: {query}\nContext: {joined_context}"

    def _best_scores_across_passages(self, context_chunks: list, hypothesis: str, query: str = "") -> dict:
        """
        Score hypothesis against each passage individually, return best scores.
        This avoids truncation when many passages are concatenated (NLI models
        truncate at 512 tokens, losing gold paragraphs buried in long context).
        """
        best_entailment = -1.0
        best_scores = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}

        for chunk in context_chunks:
            premise = f"Question: {query}\nContext: {chunk}"
            scores = self._ensemble_scores(premise, hypothesis)
            if scores["entailment"] > best_entailment:
                best_entailment = scores["entailment"]
                best_scores = scores

        return best_scores

    def _make_proposition(self, text: str, query: str) -> str:
        """
        Ensure `text` is a verifiable proposition.
        Short noun-phrase answers (e.g. "Alexander Graham Bell") are not
        checkable by NLI; wrapping them as a full claim avoids spurious
        contradiction scores.
        """
        words = text.split()
        # Heuristic: fewer than 5 tokens or no verb-like word → wrap it
        has_verb = any(
            w.lower() in ("is", "are", "was", "were", "has", "have", "had",
                          "invented", "founded", "born", "died", "located",
                          "known", "called", "named", "used", "made", "created")
            for w in words
        )
        if len(words) < 5 and not has_verb:
            return f"The answer to the question is: {text}"
        return text

    def detect_sentence_level(self, answer: str, context_chunks: list, query: str = "") -> list:
        """
        Splits answer into sentences and checks each against context.

        Returns list of dicts:
          {"text": str, "label": "supported"|"unsupported"|"contradicted",
           "scores": {"entailment": float, "neutral": float, "contradiction": float},
           "granularity": "sentence"}
        """
        sentences = nltk.sent_tokenize(answer)
        # Use per-passage scoring when context is long (>3 passages)
        use_per_passage = len(context_chunks) > 3
        if not use_per_passage:
            premise = self._build_premise(query, context_chunks)
        results = []

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            hypothesis = self._make_proposition(sent, query)
            if use_per_passage:
                scores = self._best_scores_across_passages(context_chunks, hypothesis, query)
            else:
                scores = self._ensemble_scores(premise, hypothesis)
            label = self._classify(scores)
            results.append({
                "text": sent,
                "label": label,
                "scores": scores,
                "granularity": "sentence",
            })

        return results

    def detect_atomic_level(self, claims: list, context_chunks: list, query: str = "") -> list:
        """
        Checks pre-decomposed atomic claims against context.

        Returns list of dicts:
          {"text": str, "label": "supported"|"unsupported"|"contradicted",
           "scores": {"entailment": float, "neutral": float, "contradiction": float},
           "granularity": "atomic"}
        """
        use_per_passage = len(context_chunks) > 3
        if not use_per_passage:
            premise = self._build_premise(query, context_chunks)
        results = []

        for claim in claims:
            claim = claim.strip()
            if not claim:
                continue
            if use_per_passage:
                scores = self._best_scores_across_passages(context_chunks, claim, query)
            else:
                scores = self._ensemble_scores(premise, claim)
            label = self._classify(scores)
            results.append({
                "text": claim,
                "label": label,
                "scores": scores,
                "granularity": "atomic",
            })

        return results

    def compute_hallucination_metrics(self, detection_results: list) -> dict:
        """
        Computes aggregate metrics from detection results.

        Returns:
          {hallucination_rate, support_rate, contradiction_rate, unsupported_rate,
           n_claims, n_supported, n_contradicted, n_unsupported}
        """
        n_claims = len(detection_results)
        if n_claims == 0:
            return {
                "hallucination_rate": 0.0,
                "support_rate": 0.0,
                "contradiction_rate": 0.0,
                "unsupported_rate": 0.0,
                "n_claims": 0,
                "n_supported": 0,
                "n_contradicted": 0,
                "n_unsupported": 0,
            }

        n_supported = sum(1 for r in detection_results if r["label"] == "supported")
        n_contradicted = sum(1 for r in detection_results if r["label"] == "contradicted")
        n_unsupported = sum(1 for r in detection_results if r["label"] == "unsupported")

        hallucination_rate = (n_contradicted + n_unsupported) / n_claims
        support_rate = n_supported / n_claims
        contradiction_rate = n_contradicted / n_claims
        unsupported_rate = n_unsupported / n_claims

        return {
            "hallucination_rate": hallucination_rate,
            "support_rate": support_rate,
            "contradiction_rate": contradiction_rate,
            "unsupported_rate": unsupported_rate,
            "n_claims": n_claims,
            "n_supported": n_supported,
            "n_contradicted": n_contradicted,
            "n_unsupported": n_unsupported,
        }
