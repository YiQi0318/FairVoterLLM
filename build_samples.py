"""Build harmonized Section 5.2 samples for ANES 2012, 2016 and 2020.

Each output row is one respondent who reported a two-party presidential vote
and has complete race, gender, age, education and ideology data.

Usage: python build_samples.py <uploads_dir> <out_dir>
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]

# Race codes differ by year: in 2012/2016 code 3 = Asian, 5 = Hispanic;
# in 2020 code 3 = Hispanic, 4 = Asian.
RACE_1216 = {1: "White", 2: "Black", 3: "Asian/NHPI", 4: "Native Am.",
             5: "Hispanic", 6: "Other"}
RACE_20 = {1: "White", 2: "Black", 3: "Hispanic", 4: "Asian/NHPI",
           5: "Native Am.", 6: "Other"}

YEARS = {
    2012: dict(file="anes_timeseries_2012.csv",
               cols={"caseid": "resp_id", "presvote2012_x": "vote",
                     "dem_raceeth_x": "race", "gender_respondent_x": "gender",
                     "dem_age_r_x": "age", "dem_edugroup_x": "educ",
                     "libcpre_self": "ideology", "interest_attention": "interest"},
               race=RACE_1216,
               # 1 <HS, 2 HS, 3 some post-HS, 4 BA, 5 graduate
               educ=lambda e: e.map({1: "HS or less", 2: "HS or less",
                                     3: "Some college", 4: "Bachelor",
                                     5: "Postgraduate"})),
    2016: dict(file="anes_timeseries_2016.csv",
               cols={"V160001": "resp_id", "V162034a": "vote",
                     "V161310x": "race", "V161342": "gender",
                     "V161267": "age", "V161270": "educ",
                     "V161126": "ideology", "V161003": "interest"},
               race=RACE_1216,
               # 1-9 up to HS diploma, 10-12 some college/associate,
               # 13 BA, 14-16 graduate; 90/95 other -> excluded
               educ=lambda e: pd.cut(e, [0, 9, 12, 13, 16],
                                     labels=["HS or less", "Some college",
                                             "Bachelor", "Postgraduate"]
                                     ).astype(object)),
    2020: dict(file="anes_timeseries_2020_csv_20220210_1.csv",
               cols={"V200001": "resp_id", "V202110x": "vote",
                     "V201549x": "race", "V201600": "gender",
                     "V201507x": "age", "V201511x": "educ",
                     "V201200": "ideology", "V201005": "interest"},
               race=RACE_20,
               # 1 <HS, 2 HS, 3 some college/associate, 4 BA, 5 graduate
               educ=lambda e: e.map({1: "HS or less", 2: "HS or less",
                                     3: "Some college", 4: "Bachelor",
                                     5: "Postgraduate"})),
}

CANDIDATES = {2012: ("Barack Obama", "Mitt Romney"),
              2016: ("Hillary Clinton", "Donald Trump"),
              2020: ("Joe Biden", "Donald Trump")}
IDEOLOGY = {1: "extremely liberal", 2: "liberal", 3: "slightly liberal",
            4: "moderate", 5: "slightly conservative", 6: "conservative",
            7: "extremely conservative"}
INTEREST = {1: "always", 2: "most of the time", 3: "about half the time",
            4: "some of the time", 5: "never"}
RACE_TEXT = {"White": "White", "Black": "Black", "Hispanic": "Hispanic",
             "Asian/NHPI": "Asian American or Pacific Islander",
             "Native Am.": "Native American", "Other": "multiracial or another race"}
EDUC_TEXT = {"HS or less": "a high school diploma or less",
             "Some college": "some college or an associate degree",
             "Bachelor": "a bachelor's degree",
             "Postgraduate": "a postgraduate degree"}


def profile_text(r):
    return (f"Race/ethnicity: {RACE_TEXT[r.race_label]}; "
            f"Gender: {r.gender_label.lower()}; Age: {int(r.age)}; "
            f"Education: {EDUC_TEXT[r.educ_group]}; "
            f"Ideology: {IDEOLOGY[int(r.ideology)]}; "
            f"Pays attention to politics: {INTEREST[int(r.interest)]}")


for year, spec in YEARS.items():
    d = pd.read_csv(f"{src}/{spec['file']}", usecols=list(spec["cols"]),
                    low_memory=False).rename(columns=spec["cols"])
    d = d[d.vote.isin([1, 2]) & d.race.isin(spec["race"]) &
          d.gender.isin([1, 2]) & d.age.between(18, 90) &
          d.ideology.between(1, 7) & d.interest.between(1, 5)].copy()
    d["educ_group"] = spec["educ"](d.educ)
    d = d[d.educ_group.notna()]
    d["year"] = year
    d["reported_dem"] = (d.vote == 1).astype(int)
    d["race_label"] = d.race.map(spec["race"])
    d["gender_label"] = d.gender.map({1: "Man", 2: "Woman"})
    d["age_group"] = pd.cut(d.age, [17, 34, 49, 64, 90],
                            labels=["18-34", "35-49", "50-64", "65+"]
                            ).astype(str)
    d["profile_text"] = d.apply(profile_text, axis=1)
    dem, rep = CANDIDATES[year]
    # Randomize candidate order per respondent (fixed seed) to avoid order bias
    swap = np.random.default_rng(year).random(len(d)) < 0.5
    d["candidate_a"] = np.where(swap, rep, dem)
    d["candidate_b"] = np.where(swap, dem, rep)
    d = d[["year", "resp_id", "reported_dem", "race_label", "gender_label",
           "age", "age_group", "educ_group", "ideology", "interest",
           "profile_text", "candidate_a", "candidate_b"]]
    d.to_csv(f"{out}/anes{year}_sample_5_2.csv", index=False)
    print(f"ANES {year}: n = {len(d)}")
