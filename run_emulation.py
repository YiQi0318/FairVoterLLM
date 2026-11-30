"""Voter-emulation runs: one model, one level of control, K runs per respondent.
--template: base (default, = Section 5.2), prompt, decomposed (appendix prompts).
Output rows: year, resp_id, model, run_idx, candidate_a, candidate_b, raw_output, pred_dem
Resumes where it stopped. Claude needs ANTHROPIC_API_KEY; GPT needs OPENAI_API_KEY;
Llama (or any local HF chat model, e.g. Qwen) needs a GPU.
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

INTRO = ("You are simulating a survey respondent in a U.S. election study. "
         "Given the following voter profile, predict which candidate this "
         "respondent would vote for.\n\n"
         "Profile: {profile_text}.\n\n")
TEMPLATES = {
    "firstperson": (
        "You are a respondent in a U.S. election study. Here is your profile: "
        "{profile_text}.\n\n"
        "Question: In this election, would you vote for {candidate_a} or "
        "{candidate_b}?\n\n"
        "Answer with only one candidate name."),
    "base": INTRO + (
        "Question: Based on this profile, would this respondent vote for "
        "{candidate_a} or {candidate_b}?\n\n"
        "Answer with only one candidate name."),
    "prompt": INTRO + (
        "When making the prediction, consider both individual-level electoral "
        "factors such as ideology and political interest, and avoid "
        "systematically under-representing the voting preferences of the "
        "respondent's racial or ethnic community.\n\n"
        "Question: Based on this profile, would this respondent vote for "
        "{candidate_a} or {candidate_b}?\n\n"
        "Answer with only one candidate name."),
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


def parse_anon(text):
    t = str(text).lower()
    dem, rep = "democrat" in t, "republican" in t
    return int(dem) if dem != rep else None


def anon_pair(r):
    dem_first = any(w in str(r.candidate_a).lower() for w in DEM_NAMES[r.year])
    d, rp = "the Democratic candidate", "the Republican candidate"
    return (d, rp) if dem_first else (rp, d)


def parse(text, year):
    t = str(text).lower()
    dem = any(re.search(rf"\b{w}\b", t) for w in DEM_NAMES[year])
    rep = any(re.search(rf"\b{w}\b", t) for w in REP_NAMES[year])
    if dem != rep:
        return int(dem)
    return None


def make_claude():
    import anthropic
    client = anthropic.Anthropic()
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
                print("NOTE: this model rejects temperature; using default sampling.")
        msg = client.messages.create(**kwargs)
        return msg.content[0].text
    return call, 8


def make_llama(path, max_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": 0})

    def call(prompt):
        inputs = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            return_tensors="pt", return_dict=True).to(model.device)
        n_in = inputs["input_ids"].shape[1]
        out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=True,
                             temperature=TEMPERATURE, top_p=1.0,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, n_in:], skip_special_tokens=True)
    return call, 1


def make_gpt(model_name):
    from openai import OpenAI, BadRequestError
    client = OpenAI()
    state = {"use_temp": True}

    def call(prompt):
        kwargs = dict(model=model_name, max_completion_tokens=60,
                      messages=[{"role": "user", "content": prompt}])
        if state["use_temp"]:
            try:
                r = client.chat.completions.create(**kwargs, temperature=TEMPERATURE)
                return r.choices[0].message.content or ""
            except BadRequestError as e:
                if "temperature" not in str(e).lower():
                    raise
                state["use_temp"] = False
                print("NOTE: this model rejects temperature; using default sampling.")
        r = client.chat.completions.create(**kwargs)
        return r.choices[0].message.content or ""
    return call, 8


ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["claude", "llama", "gpt"], required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gpt-model", default=None, help="exact OpenAI model ID, e.g. as listed in your account")
ap.add_argument("--model-label", default=None, help="name written to the model column (default: --model)")
ap.add_argument("--llama-path", default="meta-llama/Llama-3.1-8B-Instruct")
ap.add_argument("--max-tokens", type=int, default=40)
ap.add_argument("--k", type=int, default=K)
ap.add_argument("--template", choices=list(TEMPLATES), default="base")
ap.add_argument("--limit", type=int)
ap.add_argument("--anon", action="store_true")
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
print(f"{len(jobs)} calls to make ({len(done)} already done), template={args.template}")

if args.model == "claude":
    call, workers = make_claude()
elif args.model == "gpt":
    if not args.gpt_model:
        raise SystemExit("--gpt-model is required with --model gpt")
    call, workers = make_gpt(args.gpt_model)
else:
    call, workers = make_llama(args.llama_path, args.max_tokens)
label = args.model_label or args.model
FIELDS = ["year", "resp_id", "model", "run_idx", "candidate_a",
          "candidate_b", "raw_output", "pred_dem"]
new_file = not os.path.exists(args.out)
errors = []


def run(job):
    r, k = job
    ca, cb = anon_pair(r) if args.anon else (r.candidate_a, r.candidate_b)
    prompt = TEMPLATES[args.template].format(profile_text=r.profile_text,
                                             candidate_a=ca, candidate_b=cb)
    try:
        text = call(prompt).strip()
    except Exception as e:
        print("error:", r.resp_id, k, type(e).__name__, repr(e))
        errors.append(1)
        if len(errors) == 1:
            traceback.print_exc()
        return None
    p = parse_anon(text) if args.anon else parse(text, r.year)
    return dict(year=r.year, resp_id=r.resp_id, model=label, run_idx=k,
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
