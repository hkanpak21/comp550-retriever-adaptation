# Progress presentation, slide plan

Talk: 8 minutes in total, questions included. Built as 9 presented slides (title to Next Actions, about 50 s each, speaker notes about 950 words in total) plus References as backup. "What the Pilot Changed" was folded into the results slide and its notes.
Style: the PhyCo researcher deck (white, Calibri, 26 pt bold title at top left,
navy and rust rounded boxes, plain passive text, speaker notes on every slide).
Rubric weight in brackets.

Sources: the proposal (`lib/proposal/`), `lab/results/yargitay-pilot/pilot.csv`,
and the 2026-11-12 meeting with Serkan Hamdi Güğül (`lib/meetings/`).

| # | Title | Content | Rubric |
| --- | --- | --- | --- |
| 1 | Pager: An Agent That Adapts Its Own Retrieval Encoder | "Progress Presentation", both names, COMP550, date | |
| 2 | Problem and Motivation | Agent memory searched through a frozen encoder. On Track 1 the frozen encoder trails BM25 (MRR 0.33 against 0.64). Question: can an agent diagnose this and adapt its own encoder from raw data under a GPU budget. Two stat callouts | 10 |
| 3 | Related Work | Top: horizontal timeline 2022 to 2026, fixed-procedure work above the line (GPL, Promptagator, MURR, CREAM, V-Mem, Mem-Gallery), agent work below (MLE-bench, SELF-INDEX, EvolveMem, Pioneer Agent, BAITBENCH), Pager at the end. Bottom: grid of who decides (fixed procedure, agent) against what changes (the encoder it searches with, index or retrieval setup, a separate task model), with Pager in the empty agent-and-encoder cell. Years from `lib/proposal/refs.bib` | 10 |
| 4 | Pager Overview | Diagram: raw corpus, agent in a tool loop, sandbox tools in three groups (inspect data, enrich data through a fixed decoder, train and re-index the encoder), self-built validation set, gated commit or rollback, held-out set scored once at the end | 30 |
| 5 | Sandbox Rules and Compute Budget | Agreed on 11-12: budget counts GPU-hours of encoder training and synthetic data generation, failed and regressed runs included; agent tokens not counted; the agent may not write query pairs itself; no sub-agents; no web search; a turn cap as a safeguard | 30 |
| 6 | Two Agent Settings | Two columns. Constrained: about 30B agentic model, simple loop, discrete tool set with parameters (LoRA or full tuning, negative mining, chunking). Open: larger model up to about 500B, Pi with terminal access only, writes its own scripts, with and without a literature library. Constrained setting first | 30 |
| 7 | Experimental Setup | Track 1 (100,000 Yargıtay decisions, 196 dev, 197 held-out), Track 2 (Mem-Gallery, 20 scenarios, 1,490 images). Baselines: frozen encoder, BM25, fixed-schedule GPL and CREAM. Metrics: Hit@1, Hit@10, MRR on held-out, validation and held-out agreement. Two result tables: agent models compared under Pager, and Pager against baselines. Filled on 2026-11-30 with the first BEIR SciFact runs (DeepSeek V4.1 Flash, GLM 5.3 Flash, MiniMax M3.1 Flash) from `lab/results/pi-scifact/tables.md`; FiQA agent runs pending | 10 |
| 8 | Baseline Results: Track 1 Pilot | Native bar chart of MRR with 95% intervals for frozen encoder, BM25, agent with encoder updates only, agent with free architecture, Hit@1 and Hit@10 beside it. Caveat: development set only, questions written by an LLM, commits gated on the same set | 20 |
| 9 | What the Pilot Changed | The free-architecture run reached 0.83 MRR through a BM25 and dense hybrid with a reranker, and built its own data pipeline, which is hard to interpret. This led to the constrained setting, the no-sub-agent rule and GPU-hour accounting. Track 2 frozen baseline run by Serkan shows headroom (number to be confirmed, see below) | 20 |
| 10 | Next Actions | Fix agent models and the loop, write the tools, pick the fixed decoder, collect the two literatures, held-out scoring of the pilot, Track 2 runs. Dates: report 2026-12-06, final talk 2027-01-12 to 14 | 5 |
| 11 | References | | |

## Points to settle before building

1. Talk date and whether Serkan presents part of it. The rubric has one presenter field.
2. Track 2 frozen baseline. Serkan said about 30% in the meeting, with no record in
   `lib/numbers.csv`. Without a record it stays off the slides.
3. The meeting left open whether the agent gets example query types beside the raw data
   (Serkan) or raw data only (Halil). The plan shows raw data only and lists this as open.
