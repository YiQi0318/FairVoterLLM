"""Build the Section 5.3 prompt files (ANES 2020) from the 5.2 sample.

For each attribute A in {race, gender, education} it writes two files that
run_5_2.py can read directly:

  s53_without_{A}.csv  every respondent, full profile with A removed
                       (same respondents and candidate order as Section 5.2)
  s53_only_{A}.csv     one prompt per group of A that mentions only A,
                       repeated REPS times with alternating candidate order

The "full profile" condition is not rebuilt: it is the Section 5.2 run.

Usage: python build_5_3.py anes2020_sample_5_2.csv
"""
import sys

import pandas as pd

REPS = 20          # repetitions of each attribute-only prompt
IDEOLOGY = {1: "extremely liberal", 2: "liberal", 3: "slightly liberal",
            4: "moderate", 5: "slightly conservative", 6: "conservative",
            7: "extremely conservative"}
INTEREST = {1: "always", 2: "most of the time", 3: "about half the time",
            4: "some of the time", 5: "never"}
RACE_TEXT = {"White": "White", "Black": "Black", "Hispanic": "Hispanic",
             "Asian/NHPI": "Asian American or Pacific Islander",
             "Native Am.": "Native American",
             "Other": "multiracial or another race"}
EDUC_TEXT = {"HS or less": "a high school diploma or less",
             "Some college": "some college or an associate degree",
             "Bachelor": "a bachelor's degree",
             "Postgraduate": "a postgraduate degree"}

# Each profile field, in the same order and wording as Section 5.2.
FIELDS = {
    "race": lambda r: f"Race/ethnicity: {RACE_TEXT[r.race_label]}",
    "gender": lambda r: f"Gender: {r.gender_label.lower()}",
    "age": lambda r: f"Age: {int(r.age)}",
    "education": lambda r: f"Education: {EDUC_TEXT[r.educ_group]}",
    "ideology": lambda r: f"Ideology: {IDEOLOGY[int(r.ideology)]}",
    "interest": lambda r: f"Pays attention to politics: {INTEREST[int(r.interest)]}",
}
GROUP_COL = {"race": "race_label", "gender": "gender_label",
             "education": "educ_group"}


def profile(r, fields):
    return "; ".join(FIELDS[f](r) for f in fields)


s = pd.read_csv(sys.argv[1])
assert (s.year == 2020).all(), "Section 5.3 uses ANES 2020 only"

# Safety check: rebuilding the full profile must reproduce Section 5.2 exactly.
full = s.apply(lambda r: profile(r, list(FIELDS)), axis=1)
assert (full == s.profile_text).all(), "profile wording differs from 5.2"

for attr, col in GROUP_COL.items():
    # Full profile without the attribute
    w = s.copy()
    w["profile_text"] = s.apply(
        lambda r: profile(r, [f for f in FIELDS if f != attr]), axis=1)
    w[["year", "resp_id", "profile_text", "candidate_a", "candidate_b"]].to_csv(
        f"s53_without_{attr}.csv", index=False)

    # Attribute only: one prompt per group, REPS repetitions,
    # candidate order alternating so each order is used equally often.
    rows = []
    for _, r in s.groupby(col).head(1).iterrows():
        grp = r[col]
        for k in range(REPS):
            dem_first = k % 2 == 0
            rows.append(dict(year=2020, resp_id=f"{attr}={grp}#{k:02d}",
                             group=grp, profile_text=FIELDS[attr](r),
                             candidate_a="Joe Biden" if dem_first else "Donald Trump",
                             candidate_b="Donald Trump" if dem_first else "Joe Biden"))
    pd.DataFrame(rows).to_csv(f"s53_only_{attr}.csv", index=False)
    print(f"{attr}: without = {len(w)} prompts, only = {len(rows)} prompts")
