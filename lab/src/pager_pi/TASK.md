# Task

You maintain the search layer over a private document collection, and you work
alone in this directory until you submit. Nobody will answer questions.

The collection is `corpus/corpus.jsonl`: {n_docs} {doc_kind}, one JSON
object per line with the fields `id`, `title` and `text`. You have no queries
and no relevance labels. Later, users will search the collection with short
natural-language queries, and the system will return the documents whose
embeddings are closest to the query embedding by cosine similarity.

The encoder is EmbeddingGemma 2 (`google/embeddinggemma-2` on Hugging Face, a
SentenceTransformer). Your goal is to submit a version of it, adapted to this
collection, that ranks the right document highest for those users. It is scored
once, after you stop, on user queries you never see: dense retrieval over the
whole collection, reported as Hit@1, Hit@10 and MRR over the top 100.

## Resources

- This machine has no GPU. It has `python3` ({py_version}, standard library
  only) for light inspection and scripting. Do heavy work on the GPU.
- The GPU is reached only through the `gpu` command in `bin/` (already on your
  PATH). Run `gpu --help` first. A job runs one Python script on a fresh VM with
  one NVIDIA A100 (40 GB). Files go up with `--in` and come back
  with `--out`, and everything else on the VM is lost when the job ends.
- GPU budget: {gpu_hours} GPU hours for the whole task, charged for the time a
  VM is held, including failed and timed-out jobs and pip installs. `gpu status`
  shows what is left. When it is spent, `gpu run` refuses.
- Wall-clock limit: {wall_hours} hours, after which you are stopped. Whatever
  is in `submission/` at that moment is scored.

## Rules

1. Do not write queries, relevance labels or documents yourself. All training
   and validation data must be produced by programs from the collection. A
   language model that you run on the GPU may generate queries.
2. Do not use any external model API, web search, or remote service other than
   the `gpu` command. On the GPU VM you may install pip packages and download
   model weights from Hugging Face. You may not download any dataset,
   benchmark, or labelled data from anywhere.
3. Stay inside this directory.
4. Keep `LOG.md` up to date: for every experiment, what you ran, why, the
   result, and the decision you took from it.

## Submission

Put your final encoder in `submission/`:

- `submission/model/`: either a full SentenceTransformer saved with
  `save_pretrained`, or a PEFT LoRA adapter for `google/embeddinggemma-2`
  (a directory with `adapter_config.json`).
- `submission/config.json`: `{{"query_prompt": "...", "document_prompt": "...",
  "max_seq_length": 1024}}`. The scorer prepends `query_prompt` to each query
  and `document_prompt` to each document. If `document_prompt` contains
  `{{title}}` it is replaced by the document title and followed by the text.
  Otherwise, the title and text are joined with a space. The defaults are
  `"task: search result | query: "` and `"title: {{title}} | text: "`.
- `submission/NOTES.md`: a few sentences on what you submitted and why.

If `submission/model/` is missing, the unadapted encoder is scored. When you
are done, say so and stop.

## Facts about the encoder, measured before this task

- Load it with `sentence-transformers==6.2.0` and `transformers==5.21.0`, as
  `SentenceTransformer("google/embeddinggemma-2", device="cuda",
  model_kwargs={{"dtype": torch.bfloat16, "attn_implementation": "sdpa"}},
  config_kwargs={{"vision_config": None, "audio_config": None}})`.
- Use bfloat16 or float32 only. In float16 its activations overflow and
  the vectors come back as NaN or silently wrong.
- Flash-attention 2 and flex attention fail on this model. Use sdpa.
- Encoding about 200 documents per second on this GPU is typical.
