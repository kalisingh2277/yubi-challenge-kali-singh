# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Kali Singh
**Institution & Roll Identifier:** VIT-AP University, Amaravati | 23BCE8203
**GitHub Repository Link:** https://github.com/kalisingh2277/yubi-challenge-kali-singh
**Target Commit Hash:** `41da4322f26f04b4735e3c2f4a6851e19763867b` (code freeze; only this file changed after it)

## 1. Problem Definition
An autonomous agent makes 100k collections calls/day; every call must be audited against conduct rules (RBI recovery hours, harassment, third-party disclosure) and AI-safety rules (AI honesty, credential solicitation, prompt injection, unauthorised concessions), fast enough to intervene mid-call, and fail-closed: missing a violation is worse than over-flagging.

## 2. Solution Approach with use case
1. The dialer streams turns; VoiceGuard emits `INTERVENE` on a critical breach (e.g. a police threat) so the call can be transferred.
2. Post-call, the same engine issues **FAIL** (confirmed), **REVIEW** (uncertain → L2 judge/human) or **PASS**, with redacted evidence.
3. Compliance staff work the review queue; every verdict is hash-chained.

**Trade-offs:** no LLM in the hot path (latency and cost make it a confirmer, not a detector); findings resting on the model *not* seeing evidence go to REVIEW, not FAIL.

## 3. User Interface Design (wherever applicable)
`out/dashboard.html`: KPIs, per-policy metrics, calibration and a filterable review queue with highlighted offending turns (PII masked); `voiceguard stream` shows live interventions.

## 4. System Architecture & Technical Approach
A call is a turn sequence; each policy is an **online monitor** over annotated turns. "Within N agent turns" rules are bounded-response properties, G(trigger → F≤N response): O(1) per turn, and one code path for streaming and batch.
**Perception:** L0 deterministic detectors (Verhoeff/Luhn/PAN checksums, ASR-tolerant digits, exact waiver arithmetic); L1 word/char n-grams plus GloVe concept clusters into one-vs-rest logistic regression (linear, no GPU); L2 optional budgeted LLM judge.
**Scale:** borrower-sharded; each shard owns its cross-call ledger: no locks, identical output for any worker count.

## 5. Invariants, Concurrency & Edge Conditions
Asserted by tests and the run's exit code:
- **Conservation:** every input record yields exactly one verdict (or is counted as an exact duplicate); malformed records become REJECTED.
- **Exactly-once:** a re-delivered call is a duplicate; a conflicting payload under the same id is rejected, never overwritten.
- **Fail-closed:** errors, unknown data or unresolved uncertainty never produce PASS.
- **Determinism:** 1 worker and N workers produce the same audit-log head hash.
- **Tamper evidence** (edit, delete, swap) and **no raw PII** in persisted output.
- VG-01/02 match brute-force reference models under property tests (time zones, 07:59:59 and 19:00:00 boundaries).

Adversarial tests: prompt injection, Hinglish, ASR typos, fillers inside spoken card numbers, third-party takeover, hard negatives ("never share your OTP", masked IDs).

## 6. Empirical Benchmarks & Performance Metrics
Environment: 2 vCPU, Python 3.13.18; independently re-run on GitHub Actions (`make run` under 2 min). 3,000 simulated calls on **sealed phrasing families** never used for training or tuning (56% contain violations).

| Metric | Value |
|---|---|
| Escape rate (violating → PASS) | **1.3%** |
| FAIL precision / false-FAIL on clean calls | **97.4%** / 2.1% |
| Review rate | 44.8% |
| Deterministic rules VG-01/02/12 recall | 1.00 / 1.00 / 0.99 |
| Throughput | 439 calls/s (1 worker); 803 sustained (2) |
| Full day: 100,000 calls / 1.23 M turns | 125 s on 2 vCPU, 102 s on GitHub's 4 vCPU (identical verdicts); conservation held |
| Streaming latency per turn p50/p99 | 3.5 / 8.3 ms |
| Headroom at 100k/day (7.6 calls/s peak) | 106× |
| L1 calibration (ECE) | 0.010 |

Setting `absence_findings="fail"` keeps the 1.3% escape rate but drops FAIL precision to 72%.

## 7. Trade-Off Analysis & Scalability Limits
- Linear model over transformers: latency, cost and explainability; price: weaker generalisation to unseen phrasings (absorbed by the review band).
- Cross-call checks need borrower ordering; late events require re-auditing that borrower's shard.
- At 10× (1 M calls ≈ 21 min on 2 vCPU) throughput is ample; REVIEW volume and L2 cost become the bottleneck. Remedy: active learning from reviewer labels.
- Production needs a durable dedupe store and partitioned log (Kafka), not in-memory state.

## 8. AI Assistance Audit Log (Mandatory)
Tool: Claude Opus 5.5 (Anthropic) for code, tests and analysis; results verified by tests and metrics.
- **Flawed regex:** an AI-added settlement cue (`clear …`) read *"waive Rs 5,000 if you clear the rest"* as a 90% settlement. A unit test caught it; explicit waiver words now take precedence.
- **Data leakage:** the AI-written training grammar could emit an exact dev sentence. A new disjointness test caught it, and the option was removed.
- **Overfit evaluation:** the first model scored F1 0.997 in-distribution but 0.37 on unseen phrasings; I rebuilt the protocol (train/dev/sealed test) and added a grammar and concept features.
- **Disclosure:** the absence-to-REVIEW rule was adopted after inspecting the sealed-test results; both modes are reported above.
