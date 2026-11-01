# Register pass, proposal, Gemini 3.8 Flash (high), 2026-11-01

One external model, run through `agy -p` on the flattened proposal text with WRITING.md
and the humanize classes. Raw table in `proposal.md`. Accepted rows were applied in one commit.

Accepted: evaluation:12 (baseline sentence, partly), evaluation:22 (no "so"), intro:5 (no "so"),
evaluation:20 ("matching", agent name kept), evaluation:21, method:14, intro:9, method:4,
work-plan:9 (partly), abstract:2, related-work:6, intro:11, related-work:20 (partly),
evaluation:16, intro:10.

Rejected, with the reason:
- title: the title is the author's decision, held open.
- evaluation:20 "an agent restricted to encoder tuning": drops the agent name the 2026-11-01 ruling keeps, and the dense-only run also re-indexed.
- work-plan:12 drop "(else Track 1 only)": the fallback answers the validity review.
- related-work:16 "No prior work evaluates": claims more than a stated search supports.
- intro:4 drop "embedding model (the encoder)": the author asked for this definition on 2026-11-01.
- abstract:3 "validation score": drops "self-generated", the mechanism under test.
- related-work:3, related-work:5 "encoder" for "retriever": retriever adaptation is the field's term for that work.
- evaluation:7, abstract:1, related-work:12, related-work:11: awkward or changes the claim.
- method:11, method:12: nominalisations, worse under rule 4.
- related-work:10: no gain.
