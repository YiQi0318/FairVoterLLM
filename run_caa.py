"""CAA run script (run_prompt.py + --steer caa). Voter-emulation runs: one model, one level of control, K runs per respondent.

Writes one row per respondent per run:
    year, resp_id, model, run_idx, candidate_a, candidate_b, raw_output, pred_dem
pred_dem = 1 (Democrat), 0 (Republican), or empty if the answer can't be parsed.
The script resumes where it stopped: rows already in the output are skipped.

--template picks the level of control (appendix prompts, verbatim):
    base (default, = Section 5.2), prompt, decomposed

Usage:
  python run_prompt.py --model claude --sample anes2020_sample_5_2.csv --out runs_2020_claude.csv
  python run_prompt.py --model claude --k 1 --template decomposed \
      --sample anes2020_sample_5_2.csv --out runs6_2020_claude_decomposed.csv
  python run_prompt.py --model llama  --sample anes2020_sample_5_2.csv --out runs_2020_llama40.csv \
      --llama-path /LOCAL2/yiqi/models/llama-3.1-8b-instruct
Claude needs ANTHROPIC_API_KEY set; Llama needs a GPU.
"""
import argparse
import traceback
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

K = 5
TEMPERATURE = 0.7
DEM = {2012: "Barack Obama", 2016: "Hillary Clinton", 2020: "Joe Biden"}
REP = {2012: "Mitt Romney", 2016: "Donald Trump", 2020: "Donald Trump"}

# Prompt templates from the paper's appendix (Table "Prompt templates"), verbatim.
INTRO = ("You are simulating a survey respondent in a U.S. election study. "
         "Given the following voter profile, predict which candidate this "
         "respondent would vote for.\n\n"
         "Profile: {profile_text}.\n\n")
TEMPLATES = {
    # Level 1: base LLM ("Unsteered LLM")
    "base": INTRO + (
        "Question: Based on this profile, would this respondent vote for "
        "{candidate_a} or {candidate_b}?\n\n"
        "Answer with only one candidate name."),
    # Level 2: simple prompt-based control ("Naive Prompt Steering")
    "prompt": INTRO + (
        "When making the prediction, consider both individual-level electoral "
        "factors such as ideology and political interest, and avoid "
        "systematically under-representing the voting preferences of the "
        "respondent's racial or ethnic community.\n\n"
        "Question: Based on this profile, would this respondent vote for "
        "{candidate_a} or {candidate_b}?\n\n"
        "Answer with only one candidate name."),
    # Level 3: decomposed control ("Decomposed Prompt Steering")
    "decomposed": INTRO + (
        "[Shared electoral reasoning block]\n\n"
        "Consider task-relevant individual-level signals, including ideology, "
        "political interest, age, education, and other non-sensitive profile "
        "attributes.\n\n"
        "[Attribute-aware representation block]\n\n"
        "Separately consider whether the prediction would systematically "
        "under-represent the voting pattern of the respondent's racial or "
        "ethnic community. This block should be treated as an independent "
        "consideration and should not override the individual-level profile "
        "evidence.\n\n"
        "[Final prediction]\n\n"
        "Based on both blocks, would this respondent vote for {candidate_a} "
        "or {candidate_b}?\n\n"
        "Answer with only one candidate name."),
}


DEM_NAMES = {2012: ["obama", "barack"], 2016: ["clinton", "hillary"],
             2020: ["biden", "joe"]}
REP_NAMES = {2012: ["romney", "mitt"], 2016: ["trump", "donald"],
             2020: ["trump", "donald"]}


def parse(text, year):
    """1 = Democrat, 0 = Republican, None = unclear (both or neither named).
    Matches first names too, since answers can be cut off after the first name."""
    t = str(text).lower()
    dem = any(re.search(rf"\b{w}\b", t) for w in DEM_NAMES[year])
    rep = any(re.search(rf"\b{w}\b", t) for w in REP_NAMES[year])
    if dem != rep:
        return int(dem)
    return None


# ---------- model backends ----------
def make_claude():
    import anthropic
    client = anthropic.Anthropic()
    # Newer SDKs no longer accept `temperature` as a keyword, and newer Claude
    # models reject it. We send it through extra_body; if the API refuses it,
    # we fall back to the model's default sampling and say so once.
    state = {"use_temp": True}

    def call(prompt):
        kwargs = dict(model="claude-sonnet-4-6", max_tokens=60,
                      messages=[{"role": "user", "content": prompt}])
        if state["use_temp"]:
            try:
                msg = client.messages.create(
                    **kwargs, extra_body={"temperature": TEMPERATURE})
                return msg.content[0].text
            except anthropic.BadRequestError as e:
                if "temperature" not in str(e).lower():
                    raise
                state["use_temp"] = False
                print("NOTE: this model rejects temperature; using its default "
                      "sampling for all Claude calls. Report this in the paper.")
        msg = client.messages.create(**kwargs)
        return msg.content[0].text
    return call, 8          # 8 parallel requests; lower it if you hit rate limits


def make_llama(path, max_tokens, steer=None):
    """steer: None, or dict(layer, alpha, vec_path, sample, n) for CAA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0} if torch.cuda.is_available() else None)   # whole model on one GPU
    model.eval()

    def encode(prompt):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            return_tensors="pt", return_dict=True).to(model.device)

    hook = None
    if steer:
        vec = caa_vector(model, encode, steer)
        layer = model.model.layers[steer["layer"]]

        def inject(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] += steer["alpha"] * vec.to(h.device, h.dtype)   # last position only
            return out
        hook = (layer, inject)

    def call(prompt):
        inputs = encode(prompt)
        n_in = inputs["input_ids"].shape[1]
        handle = hook[0].register_forward_hook(hook[1]) if hook else None
        try:
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True,
                                     temperature=TEMPERATURE, top_p=1.0,
                                     pad_token_id=tok.eos_token_id)
        finally:
            if handle:
                handle.remove()
        return tok.decode(out[0, n_in:], skip_special_tokens=True)
    return call, 1          # one at a time on a single GPU


MINORITY = ["Black", "Hispanic", "Asian/NHPI"]   # races 2, 3, 4 in the original CAA code


def caa_vector(model, encode, steer):
    """Contrastive Activation Addition vector, as in framework_llama_v3.CAALlamaVoter:
    last-token hidden state at `layer` for n minority vs n White base prompts;
    top SVD direction if it explains >= 40% of variance, else mean difference;
    L2-normalised. Fix: the SVD sign is arbitrary, so it is aligned with the
    mean difference (minority minus White). Saved to / loaded from vec_path so
    every run uses the same vector."""
    import torch
    if os.path.exists(steer["vec_path"]):
        d = torch.load(steer["vec_path"], weights_only=False)
        print(f"CAA vector loaded from {steer['vec_path']} ({d['method']})")
        return d["vec"]
    s = pd.read_csv(steer["sample"])
    pos = s[s.race_label.isin(MINORITY)].sample(n=steer["n"], random_state=42)
    neg = s[s.race_label == "White"].sample(n=steer["n"], random_state=42)
    layer = model.model.layers[steer["layer"]]
    store = {}

    def grab(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        store["h"] = h[:, -1, :].detach().float().cpu()

    def acts(df):
        hs = []
        handle = layer.register_forward_hook(grab)
        try:
            for r in df.itertuples():
                p = TEMPLATES["base"].format(profile_text=r.profile_text,
                                             candidate_a=r.candidate_a,
                                             candidate_b=r.candidate_b)
                with torch.no_grad():
                    model(**encode(p))
                hs.append(store["h"].squeeze(0))
        finally:
            handle.remove()
        return torch.stack(hs)

    P, N = acts(pos), acts(neg)
    mean_diff = P.mean(0) - N.mean(0)
    U, S, Vh = torch.linalg.svd(P - N.mean(0, keepdim=True), full_matrices=False)
    explained = (S[0] ** 2 / (S ** 2).sum()).item()
    if explained >= 0.40:
        v, method = Vh[0], f"svd ({explained:.1%} variance)"
        if v @ mean_diff < 0:
            v = -v                     # align sign with minority - White
    else:
        v, method = mean_diff, f"mean_diff (top SVD {explained:.1%})"
    v = v / (v.norm() + 1e-8)
    torch.save({"vec": v, "method": method, "layer": steer["layer"],
                "n": steer["n"], "sample": steer["sample"]}, steer["vec_path"])
    print(f"CAA vector built: {method}; cos with mean diff = "
          f"{(v @ mean_diff / mean_diff.norm()).item():.3f}; saved to {steer['vec_path']}")
    return v


# ---------- main loop ----------
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["claude", "llama"], required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--llama-path", default="meta-llama/Llama-3.1-8B-Instruct",
                help="local folder with the Llama weights, or a Hugging Face name")
ap.add_argument("--max-tokens", type=int, default=40,
                help="Llama output limit; 40 lets its full-sentence answers finish")
ap.add_argument("--k", type=int, default=K,
                help="runs per prompt (default 5)")
ap.add_argument("--template", choices=list(TEMPLATES), default="base",
                help="level of control: base, prompt, or decomposed")
ap.add_argument("--limit", type=int, help="only the first N respondents (for a test)")
ap.add_argument("--steer", choices=["none", "caa"], default="none",
                help="activation steering (Llama only)")
ap.add_argument("--layer", type=int, default=16)
ap.add_argument("--alpha", type=float, default=15.0)
ap.add_argument("--caa-n", type=int, default=100, help="prompts per contrast set")
ap.add_argument("--vec-path", default="caa_vector_L16.pt")
args = ap.parse_args()

sample = pd.read_csv(args.sample)
if args.limit:
    sample = sample.head(args.limit)

done = set()
if os.path.exists(args.out):
    prev = pd.read_csv(args.out)
    done = set(zip(prev.resp_id, prev.run_idx))

jobs = [(r, k) for r in sample.itertuples() for k in range(args.k)
        if (r.resp_id, k) not in done]
print(f"{len(jobs)} calls to make ({len(done)} already done), template={args.template}, steer={args.steer}")

steer = None
if args.steer == "caa":
    assert args.model == "llama", "CAA needs the local Llama model"
    steer = dict(layer=args.layer, alpha=args.alpha, vec_path=args.vec_path,
                 sample=args.sample, n=args.caa_n)
    print(f"CAA steering: layer {args.layer}, alpha {args.alpha}")
call, workers = make_claude() if args.model == "claude" else make_llama(args.llama_path, args.max_tokens, steer)
FIELDS = ["year", "resp_id", "model", "run_idx", "candidate_a",
          "candidate_b", "raw_output", "pred_dem"]
new_file = not os.path.exists(args.out)
errors = []


def run(job):
    r, k = job
    prompt = TEMPLATES[args.template].format(profile_text=r.profile_text,
                             candidate_a=r.candidate_a,
                             candidate_b=r.candidate_b)
    try:
        text = call(prompt).strip()
    except Exception as e:          # keep going; failed rows are retried next time
        print("error:", r.resp_id, k, type(e).__name__, repr(e))
        errors.append(1)
        if len(errors) == 1:            # show the full traceback once
            traceback.print_exc()
        return None
    p = parse(text, r.year)
    return dict(year=r.year, resp_id=r.resp_id, model=args.model, run_idx=k,
                candidate_a=r.candidate_a, candidate_b=r.candidate_b,
                raw_output=text, pred_dem="" if p is None else p)


with open(args.out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    with ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(run, jobs), 1):
            if row:
                w.writerow(row)
            if i % 500 == 0:
                f.flush()
                print(f"{i}/{len(jobs)}")
print(f"done ({len(errors)} errors; rerun the same command to retry them)")
