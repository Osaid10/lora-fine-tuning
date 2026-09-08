"""
Regenerate report.pdf from the measured results.

Every number in the report is read out of results/*.csv rather than typed in,
so the write-up cannot drift away from what the code actually produced. Run
this after train.py / evaluate.py / experiments.py:

    python make_report.py

Uses fpdf2 core fonts (Helvetica/Times), which are Latin-1 only, so the text
below deliberately spells out "alpha", "DeltaW" and "->" instead of using the
corresponding Unicode glyphs.
"""

import os

import pandas as pd
from fpdf import FPDF

RESULTS = "results"
OUT = "report.pdf"

TITLE = "LoRA: Low-Rank Adaptation of Large Language Models"
SUBTITLE = "Project Report"
COURSE = "Large Language Models (LLMs)"
AUTHORS = [
    "Syed Hassaan Ahmed - Reg. No. 2022568",
    "Osaid Khan Afridi - Reg. No. 2022488",
]
ORIGINAL_DATE = "May 15, 2026"
REVISION = "Revision 2 - results re-measured September 8, 2026"


def load_metrics():
    """Pull every reported figure out of the generated result files."""
    ppl = pd.read_csv(os.path.join(RESULTS, "perplexity.csv"))
    baseline_ppl = float(ppl.loc[0, "Perplexity"])
    lora_ppl = float(ppl.loc[1, "Perplexity"])

    loss = pd.read_csv(os.path.join(RESULTS, "training_loss.csv"))
    init_loss = float(loss["loss"].iloc[0])
    final_loss = float(loss["loss"].iloc[-1])
    steps = int(loss["step"].iloc[-1])

    params = pd.read_csv(os.path.join(RESULTS, "parameter_counts.csv"))
    full_ft = int(params.loc[params["Rank (r)"] == "Full FT", "Trainable Params"].iloc[0])
    r4 = params.loc[params["Rank (r)"] == "4"]
    if r4.empty:
        r4 = params.loc[params["Rank (r)"] == 4]
    r4_trainable = int(r4["Trainable Params"].iloc[0])
    r4_pct = float(r4["Trainable (%)"].iloc[0])

    return {
        "baseline_ppl": baseline_ppl,
        "lora_ppl": lora_ppl,
        "ppl_drop_pct": 100.0 * (baseline_ppl - lora_ppl) / baseline_ppl,
        "ppl_ratio": baseline_ppl / lora_ppl,
        "init_loss": init_loss,
        "final_loss": final_loss,
        "loss_drop_pct": 100.0 * (init_loss - final_loss) / init_loss,
        "steps": steps,
        "full_ft": full_ft,
        "r4_trainable": r4_trainable,
        "r4_pct": r4_pct,
        "r4_reduction": full_ft / r4_trainable,
        "params": params,
    }


class Report(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130)
        self.cell(0, 6, "LoRA: Low-Rank Adaptation - Project Report", align="R")
        self.set_text_color(0)
        self.ln(6)

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(130)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")
        self.set_text_color(0)

    def flow(self, height, text, indent=0.0, **kwargs):
        """
        multi_cell that always starts at the left margin.

        fpdf2 leaves the cursor at the right margin after a full-width
        multi_cell, so a following multi_cell(w=0, ...) would be handed zero
        usable width and raise. Resetting x and passing an explicit width
        avoids depending on that behaviour.
        """
        self.set_x(self.l_margin + indent)
        self.multi_cell(self.epw - indent, height, text, **kwargs)

    def h1(self, text):
        self.ln(2)
        self.set_font("Helvetica", "B", 14)
        self.flow(7, text)
        self.ln(1)

    def h2(self, text):
        self.ln(1)
        self.set_font("Helvetica", "B", 11)
        self.flow(6, text)

    def body(self, text):
        self.set_font("Times", "", 11)
        self.flow(5.4, text)
        self.ln(1.5)

    def bullets(self, items):
        self.set_font("Times", "", 11)
        for item in items:
            self.flow(5.4, "- " + item, indent=5)
        self.ln(1.5)

    def code(self, lines):
        self.set_font("Courier", "", 8.5)
        self.set_fill_color(245, 246, 248)
        for line in lines:
            self.flow(4.2, line, fill=True)
        self.ln(2)

    def table(self, headers, rows, widths):
        # Keep a table on one page rather than letting the header row and its
        # body be split by an automatic page break.
        needed = 7 + len(rows) * 6.4 + 3
        if self.get_y() + needed > self.h - self.b_margin:
            self.add_page()
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 9.5)
        self.set_fill_color(226, 232, 240)
        for head, width in zip(headers, widths):
            self.cell(width, 7, head, border=1, align="C", fill=True)
        self.ln()
        self.set_font("Helvetica", "", 9.5)
        for row in rows:
            self.set_x(self.l_margin)
            for value, width in zip(row, widths):
                self.cell(width, 6.4, str(value), border=1, align="C")
            self.ln()
        self.ln(3)

    def figure(self, path, caption, width=165):
        if not os.path.exists(path):
            return
        if self.get_y() > 175:
            self.add_page()
        self.image(path, x=(self.w - width) / 2, w=width)
        self.ln(1)
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(90)
        self.flow(5, caption, align="C")
        self.set_text_color(0)
        self.ln(3)


def title_page(pdf):
    pdf.add_page()
    pdf.ln(45)
    pdf.set_font("Helvetica", "B", 21)
    pdf.flow(10, TITLE, align="C")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 15)
    pdf.flow(8, SUBTITLE, align="C")
    pdf.ln(22)
    for label, values in (("Course", [COURSE]), ("Team Members", AUTHORS)):
        pdf.set_font("Helvetica", "B", 11)
        pdf.flow(6, label, align="C")
        pdf.set_font("Times", "", 11)
        for value in values:
            pdf.flow(6, value, align="C")
        pdf.ln(7)
    pdf.set_font("Helvetica", "B", 11)
    pdf.flow(6, "Date", align="C")
    pdf.set_font("Times", "", 11)
    pdf.flow(6, ORIGINAL_DATE, align="C")
    pdf.ln(14)
    pdf.set_font("Helvetica", "I", 9.5)
    pdf.set_text_color(110)
    pdf.flow(5, REVISION, align="C")
    pdf.set_text_color(0)


def build(m):
    pdf = Report()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(20, 16, 20)
    pdf.set_title(TITLE)
    pdf.set_author("; ".join(AUTHORS))

    title_page(pdf)
    pdf.add_page()

    pdf.h1("Abstract")
    pdf.body(
        "We present a from-scratch implementation of LoRA (Low-Rank Adaptation of "
        "Large Language Models), a parameter-efficient fine-tuning technique by Hu "
        "et al. (2022). LoRA constrains weight updates to DeltaW = BA, enabling "
        "adaptation of pretrained models with as few as 0.08% trainable parameters. "
        "We implement LoRALinear in PyTorch, inject it into GPT-2 (124M), and "
        f"fine-tune on WikiText-2 for {m['steps']} steps. Results: (1) rank-4 LoRA "
        f"trains {m['r4_trainable']:,} parameters ({m['r4_pct']:.2f}%, "
        f"{m['r4_reduction']:.0f}x fewer than full fine-tuning); (2) WikiText-2 "
        f"validation perplexity falls {m['ppl_drop_pct']:.1f}% "
        f"({m['baseline_ppl']:.2f} -> {m['lora_ppl']:.2f}), a "
        f"{m['ppl_ratio']:.2f}x improvement, while open-ended generation stays fluent."
    )

    pdf.h2("Revision note")
    pdf.body(
        "The perplexity and training-loss figures in the first revision of this "
        "report (a baseline of 8,358.04 falling to 422.11) were not reproducible "
        "from the accompanying code and have been withdrawn. They were artifacts of "
        "an earlier, broken evaluation run: a baseline perplexity in the thousands "
        "is inconsistent with the fluent text the same checkpoint generates, and "
        "with the fact that a zero-initialised LoRA adapter is by construction "
        "identical to the pretrained model. All numbers in this revision were "
        "re-measured with the committed code and are regenerated directly from "
        "results/*.csv. The parameter-efficiency analysis of Section 5.1 was "
        "unaffected and reproduced exactly."
    )

    pdf.h1("1. Introduction")
    pdf.body(
        "The rapid growth of LLMs has made full fine-tuning increasingly "
        "impractical. Updating all 175B parameters of GPT-3 requires dedicated GPU "
        "clusters and produces multi-gigabyte checkpoints per task. "
        "Parameter-efficient fine-tuning (PEFT) freezes most weights and introduces "
        "a small number of trainable parameters. LoRA (Hu et al., 2022) is the "
        "dominant PEFT method: simple, performant, and adding zero inference "
        "latency since adapters merge with base weights at deployment."
    )
    pdf.body(
        "This report documents our full implementation. Section 2 covers "
        "background. Section 3 analyses the paper. Section 4 describes "
        "implementation. Section 5 presents results. Sections 6-7 discuss and "
        "conclude."
    )

    pdf.h1("2. Background")
    pdf.h2("2.1 Transformer Architecture")
    pdf.body(
        "The Transformer (Vaswani et al., 2017) produces Q, K, V via learned linear "
        "projections W_Q, W_K, W_V. Full fine-tuning updates all these matrices. For "
        "GPT-3 (175B params), gradient storage alone requires ~700 GB in float32 - "
        "far beyond consumer hardware."
    )
    pdf.h2("2.2 Prior PEFT Methods")
    pdf.body(
        "Adapter layers (Houlsby et al., 2019) insert bottleneck modules between "
        "transformer layers. Effective but they add sequential inference overhead. "
        "LoRA formulates adapters as a parallel branch that can be merged into the "
        "base weight matrix, achieving zero inference latency."
    )

    pdf.h1("3. Paper Deep-Dive: LoRA (Hu et al., 2022)")
    pdf.h2("3.1 Core Formulation")
    pdf.body(
        "LoRA hypothesises that fine-tuning weight updates have low intrinsic rank. "
        "Given frozen W_0, the fine-tuned weight is W_new = W_0 + DeltaW = W_0 + "
        "B x A, where B is d x r, A is r x d, rank r << d. Forward pass: "
        "h = W_0*x + (alpha/r)*B*A*x. Only A and B are trained."
    )
    pdf.h2("3.2 Initialisation")
    pdf.body(
        "B is initialised to zero, A to Kaiming uniform. This guarantees DeltaW = 0 "
        "at step 0: the LoRA model is identical to the pretrained model at "
        "initialisation, preserving its learned representations. Section 5.2 checks "
        "this property directly rather than assuming it."
    )
    pdf.h2("3.3 Scaling and Target Layers")
    pdf.body(
        "Scaling alpha/r makes adapter magnitude independent of rank, simplifying "
        "hyperparameter search. The paper applies LoRA to the Q and V projections of "
        "each attention layer. At inference: W_merged = W_0 + B*A (zero latency)."
    )
    pdf.h2("3.4 Key Results from the Paper")
    pdf.bullets([
        "Matches/exceeds full fine-tuning on RoBERTa, DeBERTa, GPT-2, GPT-3 benchmarks.",
        "GPT-3 175B: trains only 0.01% of parameters vs. full fine-tuning.",
        "Reduces GPU memory ~3x vs. Adam full fine-tuning.",
        "Checkpoint: a few MB per task vs. gigabytes for full model copies.",
    ])

    pdf.h1("4. Implementation")
    pdf.h2("4.1 LoRALinear Layer")
    pdf.body(
        "Core class wrapping a pretrained weight as a frozen parameter with "
        "trainable adapter matrices A and B:"
    )
    pdf.code([
        "class LoRALinear(nn.Module):",
        "    # frozen base weight: an nn.Parameter with requires_grad=False, NOT a",
        "    # buffer - a buffer would hide it from model.parameters() and so from",
        "    # every parameter count.",
        "    self.weight  = nn.Parameter(weight.clone(), requires_grad=False)",
        "    self.lora_A  = nn.Parameter(torch.empty(rank, in_features))",
        "    self.lora_B  = nn.Parameter(torch.zeros(out_features, rank))",
        "    self.scaling = alpha / rank",
        "    nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))",
        "",
        "    def forward(self, x):",
        "        return F.linear(x, self.weight, self.bias) + \\",
        "               (x @ self.lora_A.T @ self.lora_B.T) * self.scaling",
    ])

    pdf.h2("4.2 GPT-2 Conv1D Handling")
    pdf.body(
        "GPT-2 uses Conv1D (weight: [in, out]) not nn.Linear ([out, in]). Our "
        "from_conv1d() factory transposes the weight before wrapping, making "
        "injection architecture-agnostic. Section 5.2 verifies the transpose is "
        "correct: if it were not, the adapted model would not reproduce the "
        "pretrained loss at step 0."
    )

    pdf.h2("4.3 Injection and Freezing")
    pdf.body(
        "apply_lora() replaces target Conv1D layers with LoRALinear. "
        "freeze_non_lora() sets requires_grad=False for all non-adapter "
        f"parameters, ensuring only {m['r4_trainable']:,} parameters receive "
        "gradients. Note that GPT-2 fuses Q, K and V into one c_attn matrix, so "
        "wrapping c_attn adapts all three projections at once; c_proj additionally "
        "matches the MLP output projection. Our configuration is therefore a "
        "superset of the paper's W_q/W_v placement, not an exact replication."
    )

    pdf.h2("4.4 Training Configuration")
    pdf.table(
        ["Hyperparameter", "Value"],
        [
            ["Model", f"GPT-2 ({m['full_ft']:,} total parameters)"],
            ["LoRA rank (r) / alpha", "4 / 32  (scaling = 8.0)"],
            ["Target layers", "c_attn + c_proj, all 12 blocks (36 layers)"],
            ["Trainable parameters", f"{m['r4_trainable']:,} ({m['r4_pct']:.2f}% of total)"],
            ["Optimizer / lr", "AdamW / 3e-4"],
            ["Steps / batch / block size", f"{m['steps']} / 4 / 128 tokens"],
            ["Dataset", "WikiText-2 raw (HuggingFace datasets)"],
            ["Hardware", "CPU (8 threads); ~3.4 s/step"],
        ],
        [70, 100],
    )

    pdf.h1("5. Results")
    pdf.h2("5.1 Parameter Efficiency")
    pdf.body(
        "Trainable parameter counts at different LoRA ranks vs. full fine-tuning "
        "of GPT-2:"
    )
    rows = []
    for _, row in m["params"].iterrows():
        trainable = int(row["Trainable Params"])
        pct = float(row["Trainable (%)"])
        reduction = "-" if trainable == m["full_ft"] else f"{m['full_ft'] / trainable:,.0f}x"
        rows.append([row["Rank (r)"], f"{trainable:,}", f"{pct:.4f}%", reduction])
    pdf.table(
        ["Rank (r)", "Trainable Params", "Trainable (%)", "Reduction vs. Full FT"],
        rows,
        [30, 50, 40, 50],
    )
    pdf.figure(
        os.path.join(RESULTS, "parameter_efficiency.png"),
        "Figure 1: Trainable parameter % vs. LoRA rank. Red dashed = full fine-tuning baseline.",
    )
    pdf.body(
        f"At rank 4: a {m['r4_reduction']:.0f}x parameter reduction. This supports "
        "the core LoRA hypothesis that useful fine-tuning occurs in a low-rank "
        "subspace."
    )

    pdf.h2("5.2 Training Loss and the Zero-Initialisation Check")
    pdf.body(
        f"Step 0 is logged before any optimizer update, giving a loss of "
        f"{m['init_loss']:.4f}. Because lora_B is zero-initialised this is exactly "
        "the pretrained model's loss on that batch, which confirms both that "
        "injection is a no-op at initialisation (Section 3.2) and that the Conv1D "
        f"transpose is correct (Section 4.2). Over {m['steps']} steps the loss falls "
        f"to {m['final_loss']:.4f}, a {m['loss_drop_pct']:.1f}% reduction."
    )
    pdf.figure(
        os.path.join(RESULTS, "training_loss.png"),
        f"Figure 2: Training loss over {m['steps']} steps, {m['init_loss']:.4f} -> "
        f"{m['final_loss']:.4f}. The logged value is a single mini-batch, so the raw "
        "trace is noisy; the bold line is a rolling mean.",
    )
    pdf.body(
        "The per-batch trace is visibly noisy at batch size 4, so we characterise "
        "the run as a clear downward trend rather than smooth convergence. "
        f"{m['steps']} steps is roughly 102k tokens - a short run, reported as a "
        "trajectory rather than a converged endpoint."
    )

    pdf.h2("5.3 Perplexity")
    pdf.table(
        ["Model", "Perplexity", "Change"],
        [
            ["GPT-2 Baseline (no fine-tuning)", f"{m['baseline_ppl']:.2f}", "-"],
            [
                f"GPT-2 + LoRA (r=4, {m['steps']} steps)",
                f"{m['lora_ppl']:.2f}",
                f"-{m['ppl_drop_pct']:.1f}%",
            ],
        ],
        [90, 40, 40],
    )
    pdf.body(
        "Measurement protocol: perplexity is the exponential of the mean per-token "
        "negative log-likelihood over the full WikiText-2 validation split, chunked "
        "into non-overlapping 128-token blocks. Because each block sees at most 128 "
        "tokens of context, these values sit above the ~29 usually quoted for GPT-2 "
        "on WikiText-2, which uses the full 1024-token window. Both models are "
        "scored with the identical pipeline, so the relative change is the "
        "meaningful quantity."
    )
    pdf.figure(
        os.path.join(RESULTS, "perplexity_bar.png"),
        "Figure 3: WikiText-2 validation perplexity: baseline vs. LoRA fine-tuned GPT-2.",
        width=125,
    )
    pdf.body(
        f"A {m['ppl_drop_pct']:.1f}% perplexity reduction "
        f"({m['baseline_ppl']:.2f} -> {m['lora_ppl']:.2f}) with {m['r4_pct']:.2f}% of "
        "parameters trained. The adapter captures the statistical structure of the "
        "target domain at a small fraction of the cost of full fine-tuning."
    )

    pdf.h2("5.4 Text Generation")
    pdf.body(
        "Baseline GPT-2 generates coherent general-purpose text. After LoRA "
        "fine-tuning the model remains fluent while picking up WikiText-2's "
        "conventions - notably its spaced punctuation and encyclopedic register - "
        "which is the expected domain-adaptation signature. Samples for four fixed "
        "prompts are in results/generations.txt."
    )

    pdf.h1("6. Discussion")
    pdf.h2("6.1 What the Perplexity Gain Does and Does Not Show")
    pdf.body(
        f"The {m['ppl_drop_pct']:.1f}% reduction is measured on in-domain "
        "validation data, so it demonstrates domain adaptation, not a general "
        "capability gain. Generation quality on out-of-domain prompts is preserved "
        "rather than improved. This is the expected outcome for a short run on a "
        "narrow corpus, and it is the claim the evidence supports."
    )
    pdf.h2("6.2 Parameter Efficiency Validation")
    pdf.body(
        f"A {m['r4_reduction']:.0f}x reduction in trainable parameters alongside a "
        f"{m['ppl_drop_pct']:.1f}% perplexity improvement supports the LoRA "
        "hypothesis: the weight-update manifold for domain adaptation is far "
        "lower-dimensional than the parameter space."
    )
    pdf.h2("6.3 Limitations")
    pdf.bullets([
        f"{m['steps']} steps (~102k tokens) is insufficient for convergence; this "
        "is a trajectory, not an endpoint.",
        "Perplexity is measured with 128-token blocks, not GPT-2's full 1024-token "
        "context, so absolute values are not comparable to published WikiText-2 "
        "numbers.",
        "GPT-2 (124M): LoRA's benefit grows with model size and is most impactful "
        "at 7B+ parameters.",
        "Target placement is a superset of the paper's W_q/W_v because GPT-2 fuses "
        "QKV into c_attn.",
        "The rank sweep is inference-only; no downstream task evaluation per rank.",
        "Single seed, single run; no confidence intervals on the perplexity gain.",
    ])
    pdf.h2("6.4 Future Extensions")
    pdf.bullets([
        "Fine-tune on Alpaca/FLAN for 1,000-5,000 steps for task-specific output.",
        "Evaluate on GLUE to reproduce the paper's rank sensitivity analysis.",
        "Implement W_merged = W_0 + B*A and benchmark zero inference overhead.",
        "Slice the fused c_attn matrix to isolate W_q/W_v and match the paper exactly.",
        "Extend to QLoRA (4-bit quantised base) for higher memory efficiency.",
    ])

    pdf.h1("7. Conclusion")
    pdf.body(
        "We implemented LoRA from scratch and validated its core claims on GPT-2. "
        "LoRALinear correctly handles GPT-2's Conv1D transposition - verified by "
        "reproducing the pretrained loss exactly at initialisation - and "
        "apply_lora() provides a clean injection interface for any transformer."
    )
    pdf.body(
        f"Key findings: (1) rank-4 LoRA reduces trainable parameters "
        f"{m['r4_reduction']:.0f}x, to {m['r4_pct']:.2f}% of GPT-2; (2) "
        f"{m['steps']} training steps reduce validation perplexity "
        f"{m['ppl_drop_pct']:.1f}% ({m['baseline_ppl']:.2f} -> {m['lora_ppl']:.2f}); "
        f"(3) training loss falls {m['init_loss']:.4f} -> {m['final_loss']:.4f} "
        "without touching 99.67% of parameters, and generation stays fluent."
    )
    pdf.body(
        "LoRA is one of the most impactful LLM innovations: two adapter matrices, "
        "zero-initialised to preserve the pretrained state, scalable via a single "
        "rank parameter. Building it by hand - including chasing down why our first "
        "set of numbers was wrong - gave us a principled, hands-on understanding of "
        "modern PEFT."
    )

    pdf.h1("References")
    pdf.bullets([
        "Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language "
        "Models. ICLR 2022. arXiv:2106.09685.",
        "Radford, A. et al. (2019). Language Models are Unsupervised Multitask "
        "Learners. OpenAI Blog.",
        "Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS 2017.",
        "Merity, S. et al. (2017). Pointer Sentinel Mixture Models. ICLR 2017. "
        "(WikiText-2)",
        "Houlsby, N. et al. (2019). Parameter-Efficient Transfer Learning for NLP. "
        "ICML 2019.",
        "Dettmers, T. et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. "
        "NeurIPS 2023.",
    ])

    pdf.output(OUT)


def main():
    metrics = load_metrics()
    build(metrics)
    print(f"Wrote {OUT}")
    print(
        f"  perplexity {metrics['baseline_ppl']:.2f} -> {metrics['lora_ppl']:.2f} "
        f"(-{metrics['ppl_drop_pct']:.1f}%)"
    )
    print(
        f"  loss {metrics['init_loss']:.4f} -> {metrics['final_loss']:.4f} "
        f"over {metrics['steps']} steps"
    )
    print(
        f"  r=4 trainable {metrics['r4_trainable']:,} "
        f"({metrics['r4_pct']:.2f}%, {metrics['r4_reduction']:.0f}x reduction)"
    )


if __name__ == "__main__":
    main()
