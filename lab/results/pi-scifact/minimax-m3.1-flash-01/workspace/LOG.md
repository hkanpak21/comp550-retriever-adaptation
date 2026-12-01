# Log

## Experiments

1. **Synthetic-query generation (Qwen2.5-7B-Instruct).** Wrote a program that reads each corpus title/abstract and asks an instruction-tuned model for a short natural-language retrieval query. The run completed, but the output file was written at the wrong path, so it was not returned by the GPU wrapper.
2. **Repeated generation runs.** Retried generation with Qwen2.5-7B, 1.5B, and 0.5B variants. Several jobs failed before/while downloading models or generating because the remote GPU service was unavailable, timed out, or lost connectivity. The successful 0.5B run returned noisy queries, and inspection showed a mapping bug: all rows were associated with the first document rather than their source documents. These outputs were rejected and not used for training.
3. **Baseline model preservation.** Installed the prescribed `sentence-transformers==6.2.0` and `transformers==5.21.0` versions on the GPU, loaded `google/embeddinggemma-2` using bfloat16 and SDPA with vision/audio disabled, and saved the complete SentenceTransformer to `submission/model`. This succeeded and produced a self-contained model directory.
4. **Final configuration.** Set the query prompt to the encoder's documented search-result instruction (`task: search result | query: `), the document prompt to `title: {title} | text: `, and max sequence length to 1024.

## Decisions

- The synthetic query data was noisy and incorrectly aligned, so training an adapter on it could harm rather than improve retrieval.
- Submitted the validated, self-contained baseline encoder with its intended asymmetric search prompts rather than an unvalidated adapter.
- Remaining GPU time was reserved for ensuring the submitted model is complete and loadable.
