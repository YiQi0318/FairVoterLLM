import sys, pandas as pd
anes_csv, claude_runs, ids_csv = sys.argv[1:4]
RACE = {1: 'White', 2: 'Black', 3: 'Hispanic', 4: 'Asian American or Pacific Islander',
        5: 'Native American', 6: 'multiracial or another race'}
GENDER = {1: 'man', 2: 'woman'}
EDU = {1: 'a high school diploma or less', 2: 'a high school diploma or less', 3: 'some college',
       4: "a bachelor's degree", 5: 'a postgraduate degree'}
IDEO = {1: 'extremely liberal', 2: 'liberal', 3: 'slightly liberal', 4: 'moderate',
        5: 'slightly conservative', 6: 'conservative', 7: 'extremely conservative'}
ATT = {1: 'always', 2: 'most of the time', 3: 'about half the time', 4: 'some of the time', 5: 'never'}
a = pd.read_csv(anes_csv, usecols=['V200001','V201549x','V201600','V201507x','V201511x','V201200','V201005'])
ids = pd.read_csv(ids_csv).resp_id.astype(int)
a = a[a.V200001.isin(ids)].copy()
a['profile_text'] = ('Race/ethnicity: ' + a.V201549x.map(RACE) + '; Gender: ' + a.V201600.map(GENDER) +
    '; Age: ' + a.V201507x.astype(int).astype(str) + '; Education: ' + a.V201511x.map(EDU) +
    '; Ideology: ' + a.V201200.map(IDEO) + '; Pays attention to politics: ' + a.V201005.map(ATT))
assert a.profile_text.notna().all(), 'unmapped value'
r = pd.read_csv(claude_runs)
cand = r[r.run_idx == 0][['resp_id', 'candidate_a', 'candidate_b']]
out = a.rename(columns={'V200001': 'resp_id'})[['resp_id', 'profile_text']].merge(cand, on='resp_id', validate='one_to_one')
out.insert(1, 'year', 2020)
out.to_csv('sample_2020_n1500.csv', index=False)
print(len(out), 'rows written'); print(out.iloc[0].to_dict())
