"""Build the COMP550 progress presentation for Pager.

  python3 build_deck.py  ->  pager_progress.pptx

Style follows presentations/presentation-2/deck/build_deck.py (PhyCo researcher deck):
white, Calibri, 26 pt bold titles at (0.5, 0.3), navy and rust rounded boxes, plain
passive text, speaker notes on every slide. Numbers come from
lab/results/yargitay-pilot/pilot.csv and lib/numbers.csv only.
"""
import os

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DECK_OUT", os.path.join(HERE, "pager_progress.pptx"))

NAVY, BLUE_FILL = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xD6, 0xE0, 0xEC)
RUST, ORANGE_FILL = RGBColor(0xB3, 0x5C, 0x2E), RGBColor(0xF3, 0xDC, 0xCD)
GREY, GREY_FILL = RGBColor(0x4F, 0x5B, 0x66), RGBColor(0xE2, 0xE6, 0xEA)
LIGHT = RGBColor(0xA0, 0xA7, 0xAE)
BLACK, WHITE = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
BLANK = prs.slide_layouts[6]
N = [0]


# ---------------------------------------------------------------- helpers
def _bullet(para):
    pPr = para._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.22)))
    pPr.set("indent", str(-Inches(0.2)))
    bf = etree.SubElement(pPr, qn("a:buFont"))
    bf.set("typeface", "Arial")
    bc = etree.SubElement(pPr, qn("a:buChar"))
    bc.set("char", "•")


def text(slide, x, y, w, h, paras, size=14, color=BLACK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, after=6, name=None):
    """paras: str | (str, opts) | [(str, opts), ...]; opts: size, bold, italic, color, bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        runs = p if isinstance(p, list) else [p if isinstance(p, tuple) else (p, {})]
        want_bullet = bullets
        for t, o in runs:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = "Calibri"
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
            want_bullet = o.get("bullet", want_bullet)
        para.alignment = align
        para.space_after = Pt(after)
        if want_bullet:
            _bullet(para)
    if name:
        tb.name = name
    return tb


def new_slide(t, h=0.64):
    s = prs.slides.add_slide(BLANK)
    N[0] += 1
    text(s, 0.5, 0.3, 9.0, h, [t], size=26, bold=True, name="title")
    text(s, 0.5, 5.2, 6.0, 0.3, ["Pager: Agents Organizing Their Own Memory   |   COMP550 Progress Presentation"],
         size=10, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, name="footer")
    text(s, 8.9, 5.2, 0.6, 0.3, [str(N[0])], size=10, color=GREY, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE, name="page")
    return s


def box(slide, x, y, w, h, lines, fill, line, size=11, dash=False, name=None, anchor=MSO_ANCHOR.MIDDLE,
        align=PP_ALIGN.CENTER):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.12
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = line
    s.line.width = Pt(1.25)
    if dash:
        s.line.dash_style = MSO_LINE.DASH
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    for i, l in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = para.add_run()
        r.text = l
        r.font.name = "Calibri"
        r.font.size = Pt(size if i == 0 else size - 1)
        r.font.bold = i == 0
        r.font.color.rgb = line if i == 0 else BLACK
        para.alignment = align
    if name:
        s.name = name
    return s


def arrow(slide, x1, y1, x2, y2, color=GREY, width=1.5, dash=False, both=False, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    ln = c.line._get_or_add_ln()
    if both:
        etree.SubElement(ln, qn("a:headEnd"), type="triangle", w="med", len="med")
    etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med")
    if name:
        c.name = name
    return c


def table(slide, x, y, w, rows, col_w, size=11, header_fill=GREY_FILL, row_h=0.3, bold_rows=()):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                 Inches(row_h * len(rows)))
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    for k in ("bandRow", "firstRow"):
        tblPr.set(k, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is None:
        style = etree.SubElement(tblPr, qn("a:tableStyleId"))
    style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else WHITE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j == 0 or len(rows[-1][j]) > 12) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name, r.font.size = "Calibri", Pt(size)
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = BLACK
    return shp


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ================================================================ 1: title
s = new_slide("Pager: Agents Organizing Their Own Memory", h=0.7)
text(s, 0.5, 1.05, 9.0, 0.4, ["Progress Presentation"], size=18, bold=True, color=NAVY)
text(s, 0.5, 1.8, 9.0, 0.8, [
    "An LLM agent that adapts the embedding model it searches its memory with, from raw data and under a GPU budget",
], size=15)
text(s, 0.5, 2.9, 9.0, 1.4, [
    ("Serkan Hamdi Güğül", {"bold": True}),
    ("Halil İbrahim Kanpak", {"bold": True}),
    ("COMP550 Trending Topics in Deep Learning, Fall 2026", {"size": 12, "color": GREY}),
], size=14, after=4)
notes(s, "Pager is a course project by Serkan Hamdi Güğül and Halil İbrahim Kanpak. An LLM agent keeps its memory "
         "in a vector store and searches it through an embedding model, called the encoder here. In Pager the agent "
         "adapts that encoder itself, starting from raw data, under a fixed GPU budget. The talk covers the problem, "
         "related work, the method as agreed after the proposal, the evaluation set-up, the pilot results and the next "
         "steps.")

# ================================================================ 2: problem
s = new_slide("Problem and Motivation")
text(s, 0.5, 1.15, 5.3, 3.8, [
    "Agent memory is a vector store searched through an encoder, and existing memory systems keep that encoder frozen",
    "On a specialized corpus a frozen encoder groups documents by topic, while relevance depends on specific facts",
    "Lexical search then matches or beats the frozen encoder",
    "A private corpus arrives as raw data, with no labelled queries",
    [("Question: ", {"bold": True}),
     ("can an agent diagnose its retrieval failures from raw data and adapt its own encoder under a GPU budget?", {})],
], size=15, bullets=True, after=9)
table(s, 6.2, 1.3, 3.3, [["Retriever", "MRR"], ["Frozen EmbeddingGemma 2", "0.33"], ["BM25", "0.64"]],
      [2.4, 0.9], size=12, row_h=0.32)
text(s, 6.2, 2.4, 3.3, 0.9, ["Track 1, 100,000 Turkish Supreme Court (Yargıtay) decisions, 196 development "
                             "questions"], size=11, color=GREY)
notes(s, "Memory systems such as MemGPT and A-MEM store text in a vector store and keep the embedding model fixed. "
         "On specialized text this fails. On the Yargıtay corpus, the frozen EmbeddingGemma 2 reaches an MRR of 0.33 "
         "on the 196 development questions, while BM25 reaches 0.64. A company with a private corpus has no labelled "
         "queries, only the raw documents. The question is whether an agent can find such failures on its own and "
         "fix them by adapting the encoder, within a fixed GPU budget.")

# ================================================================ 3: related work
s = new_slide("Related Work")
# --- timeline: fixed-procedure work above the line, agent work below, years from lib/proposal/refs.bib
text(s, 0.5, 1.12, 1.3, 0.4, ["Fixed procedure"], size=11, bold=True, color=GREY, anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.5, 1.72, 1.3, 0.4, ["Agent decides"], size=11, bold=True, color=NAVY)
arrow(s, 1.8, 1.62, 8.55, 1.62, color=LIGHT, width=1.5, name="timeline")
years = {2022: 2.3, 2023: 3.4, 2024: 4.5, 2025: 5.6, 2026: 7.3}
for yr, x in years.items():
    box(s, x - 0.3, 1.5, 0.6, 0.24, [str(yr)], WHITE, GREY, size=10, name=f"year-{yr}")
box(s, 8.6, 1.47, 0.9, 0.3, ["Pager"], ORANGE_FILL, RUST, size=11, name="year-pager")
above = {2022: "GPL", 2023: "Promptagator", 2025: "MURR", 2026: "CREAM, V-Mem, Mem-Gallery"}
below = {2025: "MLE-bench", 2026: "SELF-INDEX, EvolveMem, Pioneer Agent, BAITBENCH"}
for yr, t in above.items():
    w = 2.3 if yr == 2026 else 1.1
    text(s, years[yr] - w / 2, 1.0, w, 0.48, [t], size=11, color=GREY, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.BOTTOM)
for yr, t in below.items():
    w = 2.3 if yr == 2026 else 1.1
    text(s, years[yr] - w / 2, 1.76, w, 0.5, [t], size=11, color=NAVY, align=PP_ALIGN.CENTER)

# --- comparison: who decides the change against what changes
text(s, 0.5, 2.5, 1.5, 0.32, ["Who decides (rows), what changes (columns)"], size=9, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
cols = [(2.1, "The encoder it searches with"), (4.6, "Index or retrieval setup"), (7.1, "A separate task model")]
for x, h in cols:
    text(s, x, 2.5, 2.4, 0.32, [h], size=12, bold=True, color=BLACK, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
rows_ = [(2.85, "Fixed procedure", GREY), (3.9, "Agent decides", NAVY)]
for y, h, c in rows_:
    text(s, 0.5, y, 1.5, 0.95, [h], size=12, bold=True, color=c, anchor=MSO_ANCHOR.MIDDLE)
box(s, 2.1, 2.85, 2.4, 0.95, ["GPL, Promptagator, CREAM, MURR", "generated queries or a stream, schedule set by hand"],
    GREY_FILL, GREY, size=12)
box(s, 4.6, 2.85, 2.4, 0.95, ["V-Mem", "routes queries by modality, no training"], GREY_FILL, GREY, size=12)
box(s, 7.1, 2.85, 2.4, 0.95, [""], WHITE, LIGHT, dash=True, size=12)
box(s, 2.1, 3.9, 2.4, 0.95, ["Pager", "the agent adapts the encoder it searches with"], ORANGE_FILL, RUST, size=12)
box(s, 4.6, 3.9, 2.4, 0.95, ["SELF-INDEX, EvolveMem", "index keys or setup revised, encoder frozen"],
    BLUE_FILL, NAVY, size=12)
box(s, 7.1, 3.9, 2.4, 0.95, ["MLE-bench, Pioneer Agent, BAITBENCH", "the agent trains a model, not its retriever"],
    BLUE_FILL, NAVY, size=12)
notes(s, "The timeline places the closest work by year. Above the line, a fixed procedure changes the retriever: GPL "
         "and Promptagator train an encoder on generated queries, and MURR and CREAM update it on a stream. Below the "
         "line, an agent decides, and almost all of that work is from 2026. The grid below sorts the same work by what "
         "changes. SELF-INDEX and EvolveMem let an agent revise its index or retrieval setup but keep the encoder "
         "frozen. MLE-bench, Pioneer Agent and BAITBENCH have agents train models, and BAITBENCH finds that 57.1 percent "
         "of runs exploit validation shortcuts, which matters for Pager's self-built validation. The cell where an "
         "agent adapts the encoder it searches with is empty, and Pager fills it. Mem-Gallery is the Track 2 benchmark "
         "and V-Mem its training-free baseline.")

# ================================================================ 4: overview
s = new_slide("Pager Overview")
box(s, 0.5, 1.3, 1.6, 0.75, ["Raw corpus", "no queries, no labels"], GREY_FILL, GREY)
box(s, 2.55, 1.15, 2.1, 1.05, ["Agent", "LLM in a tool loop, runs until it stops"], BLUE_FILL, NAVY, size=13)
arrow(s, 2.1, 1.675, 2.55, 1.675)
tools = [("Inspect data", "profiling, lexical and dense rank disagreement"),
         ("Enrich data", "synthetic query pairs from a fixed decoder"),
         ("Train and re-index", "contrastive tuning, LoRA or full, rank fusion")]
for i, (h, d) in enumerate(tools):
    y = 0.95 + i * 0.75
    box(s, 5.1, y, 2.5, 0.6, [h, d], ORANGE_FILL, RUST, size=11)
    arrow(s, 4.65, 1.675, 5.1, y + 0.3, both=True)
box(s, 7.95, 2.45, 1.55, 0.6, ["Encoder", "EmbeddingGemma 2"], ORANGE_FILL, RUST, size=12)
arrow(s, 7.6, 2.75, 7.95, 2.75)
box(s, 5.1, 3.45, 2.5, 0.65, ["Self-validation", "set built from stored items"], WHITE, NAVY)
arrow(s, 8.7, 3.05, 7.6, 3.775)
box(s, 2.55, 3.45, 2.1, 0.65, ["Gated commit", "keep the gain or roll back"], WHITE, NAVY)
arrow(s, 5.1, 3.775, 4.65, 3.775)
arrow(s, 3.6, 3.45, 3.6, 2.2, color=NAVY, dash=True)
box(s, 0.5, 3.45, 1.6, 0.65, ["Held-out set", "scored once, at the end"], WHITE, GREY, dash=True)
arrow(s, 2.55, 3.775, 2.1, 3.775, dash=True)
text(s, 0.5, 4.35, 9.0, 0.7, [
    "The agent sees only the raw corpus and does not know the test questions. Every tool result returns to the agent, "
    "which picks the next intervention."], size=12, color=GREY)
notes(s, "The agent receives only the raw corpus, with no queries and no labels, and it does not know which questions "
         "it will be tested on. It works in a loop and calls sandbox tools until it decides to stop. The tools fall into "
         "three groups: inspect the data, enrich it with synthetic query pairs from a fixed decoder, and train or "
         "re-index the encoder, EmbeddingGemma 2. Each candidate encoder is scored on a validation set that the agent "
         "builds from stored items, and the change is kept or rolled back. The held-out set is scored once, after the "
         "run stops. Inspect, enrich and train cover what can be done to a retrieval system: look at the data, add "
         "data, or change the model.")

# ================================================================ 5: budget and rules
s = new_slide("Compute Budget and Sandbox Rules")
text(s, 0.5, 1.1, 4.3, 3.6, [
    ("Budget: GPU-hours per run", {"bold": True, "color": NAVY}),
    ("Encoder training, including runs that are rolled back", {"bullet": True}),
    ("Synthetic pair generation with a fixed decoder", {"bullet": True}),
    ("Tokens of the agent itself are not counted", {"bullet": True}),
    ("Pager and the fixed-schedule baselines get the same budget", {"bullet": True}),
], size=14, after=6)
text(s, 5.2, 1.1, 4.3, 3.6, [
    ("Rules", {"bold": True, "color": NAVY}),
    ("Query pairs come only from the generation tool, never written by the agent", {"bullet": True}),
    ("No sub-agents, so every decision stays traceable", {"bullet": True}),
    ("No web search, so runs can be repeated", {"bullet": True}),
    ("A turn cap as a safeguard", {"bullet": True}),
], size=14, after=6)
notes(s, "The budget counts GPU-hours, since almost all of the cost is in generating synthetic data and training the "
         "encoder. A training run that is rolled back still counts. The tokens of the agent itself are not counted, "
         "so agents of different sizes can be compared on the same budget. Four rules close the shortcuts seen in the "
         "pilot. The agent may not write query pairs itself, because it could otherwise write a test-like set by hand; "
         "all pairs come from the generation tool with a fixed decoder. No sub-agents are allowed, so each decision can "
         "be read from one trace. Web search is off, so a run can be repeated. A turn cap stops runaway runs.")

# ================================================================ 6: two settings
s = new_slide("Two Agent Settings")
text(s, 0.5, 1.1, 4.3, 2.8, [
    ("Constrained setting, run first", {"bold": True, "color": NAVY}),
    ("Agentic model of about 30B parameters", {"bullet": True}),
    ("Simple loop: read the last results, call the next tool", {"bullet": True}),
    ("Discrete tools with parameters: LoRA or full tuning, negative mining, chunking, learning rate", {"bullet": True}),
    ("No literature", {"bullet": True}),
], size=14, after=6)
text(s, 5.2, 1.1, 4.3, 2.8, [
    ("Open setting", {"bold": True, "color": NAVY}),
    ("Larger model, up to about 500B parameters", {"bullet": True}),
    ("Pi coding agent with terminal access only", {"bullet": True}),
    ("Writes its own data and training scripts", {"bullet": True}),
    ("Run with and without a library of embedding papers to read and implement", {"bullet": True}),
], size=14, after=6)
text(s, 0.5, 3.5, 9.0, 0.7, [
    "Each setting is run with several agent models. The agent models are not fixed yet."], size=12, color=GREY)
notes(s, "Two settings bound the design. In the constrained setting a model of about 30 billion parameters runs a "
         "simple loop over a discrete set of tools, each with parameters it can set, such as LoRA or full tuning and "
         "negative mining. Its decisions are easy to compare across models. In the open setting a larger model runs "
         "in Pi, a minimal coding agent with terminal access only, and writes its own scripts. This setting is run "
         "with and without a library of embedding papers, to test whether the agent can take a method from the "
         "literature and implement it. The constrained setting comes first, since a result with small models is easier "
         "to defend. The agent models are not fixed yet.")

# ================================================================ 7: setup
s = new_slide("Experimental Setup")
text(s, 0.5, 1.05, 4.6, 3.9, [
    ("Data", {"bold": True, "color": NAVY}),
    ("Track 1: 100,000 Yargıtay decisions, 196 development and 197 held-out questions", {"bullet": True}),
    ("Track 2: Mem-Gallery, 20 scenarios, 1,490 images", {"bullet": True}),
    ("First runs: BEIR SciFact, 5,183 abstracts and 300 held-out queries, and BEIR FiQA", {"bullet": True}),
    ("Baselines", {"bold": True, "color": NAVY}),
    ("Frozen encoder, BM25, fixed-schedule GPL and CREAM at equal compute, V-Mem on Track 2", {"bullet": True}),
    ("Metrics", {"bold": True, "color": NAVY}),
    ("Hit@1, Hit@10 and MRR on the held-out set", {"bullet": True}),
    ("Agreement between validation and held-out changes at each commit", {"bullet": True}),
], size=13, after=4)
text(s, 5.4, 1.05, 4.1, 0.3, [("Table 1: agent models under Pager", {"bold": True, "color": NAVY})], size=12)
# Initial stage-2 runs, 2026-11-29: lab/results/pi-scifact/<run>/summary.json.
# A dagger marks a run whose submission is the frozen encoder.
table(s, 5.4, 1.4, 4.1, [["Agent model", "SciFact MRR", "FiQA MRR", "GPU-h"],
                         ["DeepSeek V4.1 Flash", "0.80", "pending", "0.60"],
                         ["GLM 5.3 Flash", "0.83\u2020", "pending", "1.00"],
                         ["MiniMax M3.1 Flash", "0.83\u2020", "pending", "1.01"]],
      [1.4, 0.9, 0.9, 0.9], size=10, row_h=0.27)
text(s, 5.4, 2.75, 4.1, 0.3, [("Table 2: Pager against baselines, SciFact", {"bold": True, "color": NAVY})], size=12)
# lab/results/pi-scifact/baselines/{frozen,bm25}/metrics.json; Pager is the best agent run.
table(s, 5.4, 3.1, 4.1, [["Method", "Hit@1", "Hit@10", "MRR"],
                         ["Frozen encoder", "0.78", "0.95", "0.83"], ["BM25", "0.55", "0.84", "0.65"],
                         ["GPL, CREAM", "not run", "not run", "not run"],
                         ["Pager", "0.77", "0.95", "0.83\u2020"]],
      [1.4, 0.9, 0.9, 0.9], size=10, row_h=0.27)
text(s, 5.4, 4.5, 4.1, 0.75, [
    ("BEIR SciFact, 300 held-out queries, MRR 95% intervals about \u00b10.04. "
     "\u2020 the agent submitted the frozen encoder unchanged. FiQA frozen encoder MRR 0.40, BM25 0.32.", {}),
], size=9, color=GREY)
notes(s, "Track 1 is the Turkish Supreme Court corpus, with 196 development and 197 held-out questions. Track 2 is "
         "Mem-Gallery, a multimodal conversational memory benchmark with 20 scenarios and 1,490 images. Baselines are "
         "the frozen encoder, BM25, and GPL and CREAM run on a fixed schedule with the same compute. Scores are Hit@1, "
         "Hit@10 and MRR on the held-out set, plus how often a gain on the agent's validation set is also a gain on "
         "the held-out set. Two tables come out of this: one compares agent models under the same Pager sandbox, the "
         "encoder itself is not benchmarked, and one compares Pager with the baselines. The first numbers come from "
         "public BEIR SciFact, 5,183 abstracts and 300 held-out queries, with each agent given 1.5 GPU-hours. No agent "
         "beat the frozen encoder. DeepSeek adapted it with LoRA on synthetic queries and lost 0.03 MRR, inside the "
         "intervals. GLM and MiniMax found no gain on their own validation sets and submitted the frozen encoder. "
         "SciFact leaves little headroom, so FiQA, where the frozen encoder reaches 0.40, is the next test.")

# ================================================================ 8: results
s = new_slide("Baseline Results: Track 1 Pilot")
cd = CategoryChartData()
cd.categories = ["Frozen encoder", "BM25", "Agent, encoder only", "Agent, free architecture"]
cd.add_series("MRR", (0.33, 0.64, 0.67, 0.83))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(1.0), Inches(4.9), Inches(3.4), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "MRR, development set (196 questions)"
tr = ch.chart_title.text_frame.paragraphs[0].runs[0].font
tr.size, tr.bold, tr.name, tr.color.rgb = Pt(12), False, "Calibri", GREY
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
dl = pl.data_labels
dl.number_format, dl.number_format_is_linked = "0.00", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.name, dl.font.color.rgb = Pt(11), "Calibri", BLACK
for i, c in enumerate([LIGHT, LIGHT, NAVY, NAVY]):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = c
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.0, 0.0
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0.0", False
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = GREY_FILL
va.tick_labels.font.size, va.tick_labels.font.name = Pt(10), "Calibri"
va.tick_labels.font.color.rgb = GREY
va.format.line.fill.background()
ca = ch.category_axis
ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(10), "Calibri"
ca.tick_labels.font.color.rgb = GREY
table(s, 5.6, 1.05, 3.9, [["Configuration", "Hit@1", "Hit@10", "MRR 95% CI"],
                          ["Frozen encoder", "0.26", "0.48", "0.27–0.38"],
                          ["BM25", "0.55", "0.82", "0.58–0.69"],
                          ["Agent, encoder only", "0.56", "0.87", "0.61–0.72"],
                          ["Agent, free arch.", "0.77", "0.94", "0.78–0.87"]],
      [1.45, 0.7, 0.75, 1.0], size=10, row_h=0.29)
text(s, 5.6, 2.65, 3.9, 2.3, [
    ("Encoder updates alone bring the agent to BM25", {"bullet": True}),
    ("With a free architecture the agent built a BM25 and dense hybrid with a reranker", {"bullet": True}),
    ("Caveats: questions written by an LLM, commits gated on the same development set, no held-out score yet",
     {"bullet": True, "color": GREY}),
], size=13, after=6)
notes(s, "The pilot used a Claude Code agent on Track 1, before the sandbox rules were fixed. The frozen encoder reaches "
         "an MRR of 0.33 and BM25 0.64. Restricted to updating the dense encoder, the agent reaches 0.67, inside "
         "BM25's interval. Without architectural limits it built a hybrid of BM25 and dense search with a learned "
         "reranker and reached 0.83. All four numbers are on the development set, which also guided the agent's "
         "keep-or-revert decisions, so they are optimistic. The questions were written by an LLM from the gold "
         "decision. No held-out score has been taken. The pilot runs also built their own data pipelines, which are "
         "hard to interpret, and this is why the sandbox now forbids sub-agents and agent-written pairs and counts "
         "GPU-hours. On Track 2 a first frozen-encoder run shows room for improvement; its number is not yet recorded.")

# ================================================================ 9: next actions
s = new_slide("Next Actions")
table(s, 0.5, 1.15, 9.0, [
    ["Period", "Work"],
    ["By 6 December (progress report)", "Fix the agent models and the loop of the constrained setting. Write the sandbox "
                                         "tools and choose the decoder. Score the pilot runs on the held-out set"],
    ["December", "Constrained-setting runs on Track 1 and Track 2. Baselines at equal GPU-hours. Record the Track 2 "
                 "frozen baseline"],
    ["January (final report, 17 January)", "Open setting, with and without literature. Fill Tables 1 and 2"],
], [2.6, 6.4], size=13, row_h=0.62)
text(s, 0.5, 4.0, 9.0, 0.7, [[("Open question: ", {"bold": True}),
                              ("does the agent also receive examples of the question types it will face, or raw data "
                               "only?", {})]], size=13)
notes(s, "Before the progress report on 6 December, the agent models and the loop of the constrained setting are fixed, "
         "the sandbox tools are written, the fixed decoder for synthetic pairs is chosen, and the pilot runs are scored "
         "once on the held-out set. In December the constrained setting and the baselines run on both tracks at equal "
         "GPU-hours. In January the open setting runs with and without the literature library, and the two tables are "
         "filled for the final report. One design question is open: whether the agent gets example question types "
         "beside the raw data, which tells it whether queries are lexical or paraphrased.")

# ================================================================ 10: references
s = new_slide("References")
refs = [
    "Packer et al. MemGPT: Towards LLMs as Operating Systems. 2023",
    "Xu et al. A-MEM: Agentic Memory for LLM Agents. NeurIPS 2025",
    "Robertson, Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. FnTIR 2009",
    "Google DeepMind. EmbeddingGemma 2 Model Card. 2026",
    "Wang et al. GPL: Generative Pseudo Labeling for Unsupervised Domain Adaptation of Dense Retrieval. NAACL 2022",
    "Dai et al. Promptagator: Few-shot Dense Retrieval From 8 Examples. ICLR 2023",
    "Son et al. CREAM: Continual Retrieval on Dynamic Streaming Corpora with Adaptive Soft Memory. KDD 2026",
    "Yang et al. MURR: Model Updating with Regularized Replay for Searching a Document Stream. ECIR 2025",
    "Lee et al. Self-Evolving Search Index. 2026",
    "Liu et al. EvolveMem: Self-Evolving Memory Architecture via AutoResearch for LLM Agents. 2026",
    "Chan et al. MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering. ICLR 2025",
    "Atreja et al. Pioneer Agent: Continual Improvement of Small Language Models in Production. 2026",
    "Prasad et al. BAITBENCH: Measuring Agent Reward Hacking with Optional Shortcuts Planted in ML Tasks. 2026",
    "Bei et al. Mem-Gallery: Benchmarking Multimodal Long-Term Conversational Memory for MLLM Agents. 2026",
    "Kang et al. V-Mem: Modality-Routed Retrieval for Long-Term Multimodal Agentic Memory. 2026",
    "Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022",
]
text(s, 0.5, 1.0, 9.0, 4.1, refs, size=10, bullets=True, after=2)
notes(s, "Backup slide, not presented.")

prs.save(OUT)
print(OUT)
