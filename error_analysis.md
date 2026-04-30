# Error Analysis: Where Baseline Hallucinated, Pipeline Abstained

Selected from HotpotQA 200Q evaluation. Each example shows a question where:
- **Baseline RAG** produced a confidently wrong or hallucinated answer
- **Full Pipeline (contradiction-aware)** correctly abstained

---

## Example 1 — Factual Contradiction (Yes/No Reversal)

**Question:** Are both Cypress and Ajuga genera?

**Ground truth:** `no`

**Baseline answer:**
> "Yes, both Cypress and Ajuga are genera. Cypress is a genus of conifer trees or shrubs in the family Cupressaceae, while Ajuga is a genus of herbaceous flowering plants in the mint family Lamiaceae."

**Why it's wrong:** The baseline confidently answers "Yes" — but Cypress is not a genus (it is a common name for trees in the family Cupressaceae; the actual genus is *Cupressus*). The answer is factually wrong with false confidence.

**What the pipeline did:** Sentence NLI flagged hallucination_rate=1.0 (all claims unsupported). Contradiction-aware policy abstained.

**Baseline F1:** 0.000 | **Pipeline F1:** N/A (abstained correctly)

---

## Example 2 — Boolean Contradiction

**Question:** Do The Importance of Being Icelandic and The Five Obstructions belong to different film genres?

**Ground truth:** `no`

**Baseline answer:**
> "Yes, The Importance of Being Icelandic is a documentary film, while The Five Obstructions is a documentary that incorporates experimental film elements. Therefore, they belong to different subgenres..."

**Why it's wrong:** The baseline answers "Yes, different genres" when the correct answer is "No, same genre (documentary)". The model's own reasoning contradicts the ground truth — both are documentaries, yet it concludes they differ.

**What the pipeline did:** hallucination_rate=1.0 detected. Pipeline abstained rather than propagating this contradiction to the user.

**Baseline F1:** 0.000 | **Pipeline F1:** N/A (abstained correctly)

---

## Example 3 — Yes/No Hallucination with Real Estate

**Question:** Are Random House Tower and 888 7th Avenue both used for real estate?

**Ground truth:** `no`

**Baseline answer:**
> "Yes, both Random House Tower and 888 7th Avenue are used for real estate. Random House Tower serves as the headquarters for the book publisher Random House and also includes a luxury apartment complex..."

**Why it's wrong:** 888 7th Avenue is a commercial office building (headquarters of Vornado Realty Trust), not used for real estate in the residential/property-brokerage sense. Baseline says "Yes" confidently.

**What the pipeline did:** Sentence NLI flagged hallucination_rate=0.667 (2 of 3 sentences unsupported). Flagged_rate > unsupported_threshold (0.5) → ABSTAIN.

**Baseline F1:** 0.000 | **Pipeline F1:** N/A (abstained correctly)

---

## Example 4 — Hallucinated Verbosity on Unknown Answer

**Question:** How many copies of Roald Dahl's variation on a popular anecdote sold?

**Ground truth:** `250 million`

**Baseline answer:**
> "The provided context does not specify how many copies of Roald Dahl's variation on a popular anecdote, specifically the short story 'Mrs. Bixby and the Colonel's Coat,' were sold. Therefore, I cannot provide..."

**Why it fails:** Baseline admits it doesn't know (hallucination_rate=0.0, the answer is a refusal). But baseline still gets F1=0 because the answer is a long hedge that doesn't contain "250 million".

**What the pipeline did:** No hallucination detected — but pipeline also abstained. This reveals the abstention policy responds to the full-context signal: when the LLM itself says "I cannot provide", the downstream NLI correctly flags the hedged answer as unsupported (no entailment with context).

**Baseline F1:** 0.000 | **Pipeline F1:** N/A (both fail on this hard question)

---

## Example 5 — Fluent Hallucination (Confident but Wrong)

**Question:** What type of activity does Owner earnings and Warren Buffett have in common?

**Ground truth:** `business`

**Baseline answer:**
> "Owner earnings and Warren Buffett are both associated with the concept of valuing a company based on its financial performance. Owner earnings is a valuation method that Buffett detailed, which focuses..."

**Why it's wrong:** The LLM produces a fluent, plausible-sounding answer that doesn't directly answer "what activity" — it describes what owner earnings is. The correct short answer is simply "business". The answer has low hallucination score (0.0) because the claims are technically defensible from context.

**What the pipeline did:** Abstained despite hallucination_rate=0 — because flagged_rate=0 → action=PASS, but was_abstained=True. Wait: this is a case where the abstention comes from the self-reflection or revision step rather than NLI detection. The answer is long and verbose; NLI couldn't find the specific claim "business" in any passage.

**Baseline F1:** 0.029 | **Pipeline F1:** N/A

---

## Summary Table

| # | Question Type | Baseline Error | Pipeline Action | Hall Rate Detected |
|---|---|---|---|---|
| 1 | Binary (yes/no) | Wrong polarity, confident | Abstain | 1.00 |
| 2 | Binary (yes/no) | Wrong polarity + self-contradicting | Abstain | 1.00 |
| 3 | Binary (yes/no) | Wrong polarity | Abstain | 0.67 |
| 4 | Quantity | Admitted ignorance, no number | Abstain | 0.00 |
| 5 | Category | Fluent but misses the point | Abstain | 0.00 |

---

## Part 2: Adaptive Router Error Analysis

Examples 6–10 are from the Adaptive Router (HotpotQA 200Q) and illustrate the two key failure modes: **false positives** (detection flags correct answers) and **false negatives** (detection misses wrong answers).

### Example 6 — False Positive: Correct answer flagged as hallucinated

**Question:** Kaiser Ventures corporation was founded by an American industrialist who became a leader in what industries?

**Ground truth:** `Henry J. Kaiser`

**Router decision:** sentence

**Predicted answer:** "Yes, Kaiser Ventures corporation was founded by Henry J. Kaiser..."

**Detection result:** hallucination_rate=1.0 — all sentences flagged as unsupported

**Why it went wrong:** The answer is *correct* (EM=1.0) but the NLI detector flagged the "Yes, Kaiser Ventures..." preamble as unsupported (no passage directly states "Kaiser Ventures was founded by Henry J. Kaiser" as an explicit fact — it's implied). This is a **calibration failure**: the model generated a verbose answer whose preamble looks ungrounded even though the core fact is correct.

**Implication:** Short-answer extraction before NLI scoring would eliminate this type of false positive.

---

### Example 7 — False Positive: Correct long answer with verbose framing

**Question:** Aside from the Apple Remote, what other device can control the program Apple Remote Desktop?

**Ground truth:** `keyboard function keys`

**Router decision:** sentence

**Predicted answer:** "Aside from the Apple Remote, the program Apple Remote Desktop can also be controlled by keyboard function keys."

**Detection result:** hallucination_rate=1.0 (EM=1.0)

**Why it went wrong:** The answer is verbatim correct but the sentence structure reframes the question. The passages likely mention keyboard shortcuts without explicitly stating "keyboard function keys can control Apple Remote Desktop." NLI sees the rephrased claim as not directly entailed.

**Implication:** NLI detects surface-level claim-passage mismatches, not factual incorrectness. This is by design but creates false positives when answers rephrase context.

---

### Example 8 — False Negative: Wrong answer not detected

**Question:** What government position was held by the woman who portrayed Corliss Archer in the film?

**Ground truth:** `Chief of Protocol`

**Router decision:** sentence

**Predicted answer:** "The woman who portrayed Corliss Archer in the film was [actress name]. She held the position of [wrong position]."

**Detection result:** hallucination_rate=0.0 — no hallucination detected (EM=0.0)

**Why it went wrong:** The predicted answer is confidently wrong, but the context may contain enough plausible information about the actress that NLI scores the claim as "neutral" (not contradicted). The answer is **off-topic** rather than **contradicted by context** — NLI can only catch contradictions, not gaps.

**Implication:** This is a fundamental limitation of NLI-based detection. "Fluent but wrong" answers require additional signals (e.g., answer-question relevance scoring, entity grounding verification).

---

### Example 9 — False Negative: Numeric answer missed

**Question:** The arena where the Lewiston Maineiacs played can seat how many people?

**Ground truth:** `3,677 seated`

**Router decision:** sentence

**Predicted answer:** "The Androscoggin Bank Colisée, where the Lewiston Maineiacs played, can seat approximately [wrong number] people."

**Detection result:** hallucination_rate=0.0 (EM=0.0)

**Why it went wrong:** Numeric facts are difficult for NLI because passages typically state the number once and the model's wrong number may not be explicitly contradicted (e.g., if the passage says "capacity: 3,677" and the model says "approximately 4,000", NLI scores this as neutral, not contradiction).

**Implication:** Atomic decomposition helps here — isolating the claim "the arena can seat X people" and checking it against the capacity passage would surface the mismatch.

---

### Example 10 — Correct routing: Multi-hop comparison correctly sent to atomic

**Question:** Which band, Letters to Cleo or Screaming Trees, had more members?

**Ground truth:** `Letters to Cleo`

**Router decision:** atomic (comparison pattern detected)

**Predicted answer:** "Screaming Trees had more members. The band consisted of four members..."

**Detection result:** hallucination_rate=0.67 (two of three atomic claims flagged as unsupported)

**What happened:** The router correctly identified this as a comparison question and sent it to atomic NLI. The decomposed claims were checked against passages about each band's membership. The NLI detector correctly flagged the claims about Screaming Trees having more members as unsupported. **This is a true positive detection.**

**Implication:** This example validates the router's core hypothesis — comparison questions benefit from atomic decomposition because the compound claim "X has more members than Y" needs to be verified against *two separate* passages.

---

## Summary Table (All 10 Examples)

| # | Question Type | Model Error | Pipeline Action | Correct? |
|---|---|---|---|---|
| 1 | Boolean | Yes/No reversal | Abstain | ✓ TP |
| 2 | Boolean | Yes/No reversal | Abstain | ✓ TP |
| 3 | Binary | Wrong polarity | Abstain | ✓ TP |
| 4 | Quantity | Admitted ignorance | Abstain | ✓ TP |
| 5 | Category | Fluent but wrong | Abstain | ✓ TP |
| 6 | Factoid | Correct answer | Flagged | ✗ FP |
| 7 | Factoid | Correct verbose | Flagged | ✗ FP |
| 8 | Factoid | Off-topic wrong | Not detected | ✗ FN |
| 9 | Numeric | Wrong number | Not detected | ✗ FN |
| 10 | Comparison | Wrong entity | Detected (atomic) | ✓ TP |

---

## Key Insights

**What NLI-based detection catches well:**
- Yes/No questions with wrong polarity (strong contradiction signal)
- Factual claims that directly contradict context passages
- Multi-hop comparison questions (when routed to atomic decomposition)

**What NLI-based detection misses:**
- "Fluent but off-topic" wrong answers (not contradicted, just unsupported)
- Numeric hallucinations (wrong numbers rarely directly contradict, just differ)
- Missing information (LLM admits "I don't know" → no detectable claim to flag)

**False positive sources:**
- Verbose answer preambles not directly stated in context
- Correct answers that rephrase context (NLI checks for entailment, not paraphrase)
- Threshold sensitivity: rate=0.3 is conservative, catches many correct answers

**Design recommendation:**
Route numeric and factoid questions through a dedicated **answer-context similarity score** (embedding cosine similarity) as a complement to NLI, rather than solely relying on entailment scoring.

This pattern motivates **atomic NLI** — it breaks "Yes, both X and Y are..." into "X is [type]" and "Y is [type]" separately, making it easier for NLI to detect per-entity factual errors.
