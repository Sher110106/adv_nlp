import time

from src.rag_pipeline import RAGPipeline
from src.self_reflection import SelfReflector
from src.hallucination_detector import NLIHallucinationDetector
from src.claim_decomposer import ClaimDecomposer
from src.answer_revisor import AnswerRevisor, ABSTAIN_MSG
from src.query_router import QueryComplexityRouter


class CorrectedRAGPipeline:
    def __init__(
        self,
        use_self_reflection: bool = True,
        detection_mode: str = "sentence",   # "sentence" | "atomic" | "none"
        revision_policy: str = "contradiction_aware",  # "always_revise" | "threshold_abstain" | "contradiction_aware" | "none"
        use_ensemble: bool = True,
        contradiction_threshold: float = 0.3,
        unsupported_threshold: float = 0.5,
        generator_model: str = "gpt-4o-mini",
    ):
        self.use_self_reflection = use_self_reflection
        self.detection_mode = detection_mode
        self.revision_policy = revision_policy
        self.contradiction_threshold = contradiction_threshold
        self.unsupported_threshold = unsupported_threshold

        # Core RAG pipeline
        self.rag = RAGPipeline(generator_model=generator_model)

        # Self-reflection module
        if use_self_reflection:
            self.reflector = SelfReflector()
        else:
            self.reflector = None

        # NLI detector (only load if needed)
        if detection_mode != "none":
            self.detector = NLIHallucinationDetector(use_ensemble=use_ensemble)
        else:
            self.detector = None

        # Query complexity router (only for adaptive mode)
        if detection_mode == "adaptive":
            self.router = QueryComplexityRouter()
        else:
            self.router = None

        # Claim decomposer (for atomic and adaptive modes)
        if detection_mode in ("atomic", "adaptive"):
            self.decomposer = ClaimDecomposer()
        else:
            self.decomposer = None

        # Answer revisor (only if revision is enabled)
        if revision_policy != "none":
            self.revisor = AnswerRevisor(
                contradiction_threshold=contradiction_threshold,
                unsupported_threshold=unsupported_threshold,
            )
        else:
            self.revisor = None

    def run(self, query: str, context_passages: list = None) -> dict:
        """
        Run the full self-correcting RAG pipeline.

        Returns:
            {
              "query": str,
              "answer": str,
              "original_answer": str,
              "retrieved_passages": list[str],
              "reflection_decision": str,
              "detection_results": list[dict],
              "hallucination_metrics": dict,
              "action_taken": str,
              "latency_ms": float,
              "was_abstained": bool,
            }
        """
        start_time = time.time()

        result = {
            "query": query,
            "answer": "",
            "original_answer": "",
            "retrieved_passages": [],
            "reflection_decision": "skipped",
            "detection_results": [],
            "hallucination_metrics": {},
            "action_taken": "skipped",
            "latency_ms": 0.0,
            "was_abstained": False,
            "routing_decision": "n/a",
        }

        # ------------------------------------------------------------------ #
        # Step 1: Retrieve top-k passages (or use provided context)
        # ------------------------------------------------------------------ #
        if context_passages is not None:
            passages = context_passages
        else:
            try:
                passages = self.rag.retrieve(query, top_k=5)
            except Exception as e:
                print(f"Retrieval error: {e}")
                passages = []

        result["retrieved_passages"] = passages

        # ------------------------------------------------------------------ #
        # Step 2: Self-reflection
        # ------------------------------------------------------------------ #
        if self.use_self_reflection and self.reflector is not None:
            try:
                reflection = self.reflector.assess(query, passages)
                decision = reflection.get("decision", "PROCEED")
                result["reflection_decision"] = decision

                if decision == "ABSTAIN":
                    elapsed = (time.time() - start_time) * 1000
                    result["answer"] = ABSTAIN_MSG
                    result["original_answer"] = ABSTAIN_MSG
                    result["latency_ms"] = elapsed
                    result["was_abstained"] = True
                    result["action_taken"] = "ABSTAIN"
                    return result

                elif decision == "RETRIEVE_MORE":
                    if context_passages is None:
                        # Only retrieve more from FAISS when not using external context
                        try:
                            extra_passages = self.rag.retrieve(query, top_k=3)
                            seen = set(passages)
                            for p in extra_passages:
                                if p not in seen:
                                    passages.append(p)
                                    seen.add(p)
                            result["retrieved_passages"] = passages
                        except Exception as e:
                            print(f"Extra retrieval error: {e}")

            except Exception as e:
                print(f"Self-reflection error: {e}")
                result["reflection_decision"] = "PROCEED"
        else:
            result["reflection_decision"] = "skipped"

        # ------------------------------------------------------------------ #
        # Step 3: Generate answer
        # ------------------------------------------------------------------ #
        try:
            answer = self.rag.generate(query, passages)
        except Exception as e:
            print(f"Generation error: {e}")
            answer = ABSTAIN_MSG

        result["original_answer"] = answer
        result["answer"] = answer

        # ------------------------------------------------------------------ #
        # Step 4: Hallucination detection
        # ------------------------------------------------------------------ #
        detection_results = []
        hallucination_metrics = {}

        if self.detection_mode != "none" and self.detector is not None:
            try:
                effective_mode = self.detection_mode
                if self.detection_mode == "adaptive":
                    effective_mode = self.router.classify(query)
                    result["routing_decision"] = effective_mode

                if effective_mode == "sentence":
                    detection_results = self.detector.detect_sentence_level(
                        answer, passages, query=query
                    )
                elif effective_mode == "atomic":
                    claims = self.decomposer.decompose(answer, query=query)
                    detection_results = self.detector.detect_atomic_level(
                        claims, passages, query=query
                    )

                hallucination_metrics = self.detector.compute_hallucination_metrics(
                    detection_results
                )
            except Exception as e:
                print(f"Detection error: {e}")

        result["detection_results"] = detection_results
        result["hallucination_metrics"] = hallucination_metrics

        # ------------------------------------------------------------------ #
        # Step 5: Revision
        # ------------------------------------------------------------------ #
        action_taken = "skipped"

        if self.revision_policy != "none" and self.revisor is not None:
            try:
                action = self.revisor.decide_action(
                    detection_results, policy=self.revision_policy
                )
                action_taken = action

                if action == "REVISE":
                    revised = self.revisor.revise_remove(answer, detection_results)
                    result["answer"] = revised
                    if revised == ABSTAIN_MSG:
                        result["was_abstained"] = True
                        action_taken = "ABSTAIN"

                elif action == "ABSTAIN":
                    result["answer"] = ABSTAIN_MSG
                    result["was_abstained"] = True

                # PASS: keep original answer

            except Exception as e:
                print(f"Revision error: {e}")
                action_taken = "PASS"

        result["action_taken"] = action_taken

        # ------------------------------------------------------------------ #
        # Step 6: Finalize timing
        # ------------------------------------------------------------------ #
        elapsed = (time.time() - start_time) * 1000
        result["latency_ms"] = elapsed

        return result
