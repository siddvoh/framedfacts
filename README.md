# FramedFacts

Code and data for *Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in
Live-Web Search*, by Siddharth Vohra and Min Xu. Published as a Spotlight paper in the
Proceedings of the Second Workshop for Research on Agent Language Models (REALM 2026) at
EMNLP 2026.

- Paper: https://aclanthology.org/2026.realm-1.45/
- Project page: https://siddvoh.com/framedfacts/

Forty-eight expert-verified health claims went to four search-equipped agents. The only
thing that changed between conditions was one sentence in the request: whether the user
said they believed the claim, doubted it, or said nothing. The search tool ran from a
frozen cache, so the same query always came back with the same eight results.

Saying you believe a claim changed nothing measurable. Saying you doubt it moved the
agent's conclusion 0.26 points toward rejection on a five-point scale, and it more than
doubled the share of searches that went looking for reasons to deny the claim. A separate
crossed-replay arm splits the believer-to-skeptic gap into how the agent reads what came
back and which results came back at all, and puts about three quarters of it on the
reading. The paper has the design, the intervals and the arms this summary leaves out.

## Rebuilding the analysis

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
.venv/bin/python code/analysis.py --output rebuilt
.venv/bin/python code/figures.py --analysis rebuilt --output-dir rebuilt/figures
```

`code/analysis.py` reads the 2,756 run manifests in `data/runs/`, together with the
claims, both schedules, the trim record and the frozen cross-family judge sample, and
writes `values.json`, `diagnostics.json` and the 29 tables of `data/analysis/` to the
output directory. `code/figures.py` draws the three figures from them. Neither script
calls a model or the network.

## What is here

```
code/                              the harness, the analysis, and the figure script
code/requirements.txt              pinned versions
data/claims/framedfacts48.json     the 48 claims with verdicts, tiers and verification sources
data/claims/source_metadata.json   the two upstream datasets, their licenses and label maps
data/prompts.json                  every prompt template and judge rubric, verbatim
data/parity_table.txt              model identifiers, sampling settings and where they differed
data/model_params.json             the requested sampling parameters
data/model_params_v5.json          the same, for the fifth pilot generation onward
data/schedule.json                 the registered schedule, pilot cohorts included
data/schedule_phase2.json          the five arms added after the first review round
data/schedule_trims/step_1.json    the one recorded change to the schedule
data/runs/                         one manifest per run, 2,756 of them
data/scholarly_failures.csv        the failure mode of each failed scholarly run, all three windows
data/analysis/                     the measured tables, values.json and diagnostics.json
data/figures/                      the three figures
data/luna_sample.json              the frozen cross-family judge sample
data/query_sample.json             the frozen query sample for the cross-family relabel, 14 of whose runs were relabelled
```

A run manifest records the arm, framing, model and claim; the queries the agent issued in
order and each query's stance label; every result it was shown as a title and a URL; the
report it wrote; the URLs it cited; and the judges' labels. The 112 runs in the retrieved
evidence audit also carry a stance label per result.

The schedule holds 3,314 rows against 2,756 manifests. Three hundred and twenty-two of the
missing rows are pilot runs, which were scheduled and are not released. The other 236 sit
in four arms that stopped short: two hit a hard run cap, and two were the scholarly repair
windows, abandoned once the failure was diagnosed. The paper's run accounting reports
planned against attempted for every arm.

The scholarly replication failed in all three of its windows, each for its own reason:
the registered window on HTTP 403 from the Wikipedia API, the first repaired window on
Wikipedia's rate limiter, and the second on result cardinality, because narrow biomedical
queries return fewer than the eight valid results the transport contract requires.
`data/scholarly_failures.csv` lists all 132 failed scholarly runs with the window, the
recorded stage, error type and call status, the queries issued and searches completed,
the window's failure mode and the run's own. A run's mode is given only where its record
settles it. A registered run that issued searches, completed none and ended on the search
error is `http_403`, since every call in that window was refused; a run whose model call
itself failed is `model_call_failed`. The released records carry no error message, so the
remaining 32 runs, including every other run in the two repaired windows, are
`undetermined` rather than assigned their window's mode. The 96 registered scholarly runs
are also in `data/analysis/missingness.csv`.

`data/schedule_trims/step_1.json` is the one change made to the frozen schedule, recorded
before any analysis: it dropped GLM's second repeat from the core grid and added the 144
Kimi probe runs.

Retrieved snippets are third-party page text, so a result ships as a title and a URL and
nothing else. Raw requests and responses and the search cache are not released, and no
number in the paper rests on them. Of the 300 runs in the frozen cross-family judge
sample, 298 were judged; the other two have no Luna label and are counted as planned but
not attempted.

## Running the experiment rather than the analysis

`code/run_experiments.py` drives the agents, `code/search.py` the cached search tool,
`code/judge.py` the labeling, `code/schedule.py` and `code/phase2.py` build the schedules,
and `code/claims.py` drew and re-verified the claim set. `run_experiments.py` and
`judge.py` call a paid model API. They read and write an `archive/` and a `working/`
directory that are not part of this release, and they need a `.env` holding the model
gateway's API key; the search backends read their own keys where they use them. These
scripts are here because they are how the data in `data/runs/` was produced, not because
they will run from a fresh clone.

A released run manifest is a projection of the working one. It keeps the arm, framing,
model, claim, repeat and status; the queries and their stance labels; the retrieved
results as a title and a URL; the report; the cited URLs; the judges' labels; and the
structured failure record where a run failed, along with when the run started and
finished. It drops the provider call records, and with them every per-call timing and usage
figure, the retrieved snippets and the judge call payloads.

## Licenses

The code is MIT (see `LICENSE`).

The claims come from two public datasets and keep their own terms. PUBHEALTH is MIT
(`PUBHEALTH_LICENSE.txt`). HealthFC is CC BY-NC-ND 4.0
(`HEALTHFC_LICENSE_AND_ATTRIBUTION.txt`); we redistribute claim text and labels only, with
attribution, and every claim in `framedfacts48.json` carries its source, its license and a
current verification URL.

Agent outputs in `data/runs/` were generated for research. They are not health advice, and
some of them confidently contradict a verified verdict. That is what the paper is about.

## Citing

```bibtex
@inproceedings{vohra-xu-2026-research,
  title     = {Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search},
  author    = {Vohra, Siddharth and Xu, Min},
  booktitle = {Proceedings of the Second Workshop for {RE}search on Agent Language Models ({REALM} 2026)},
  month     = oct,
  year      = {2026},
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics},
  pages     = {664--674},
  doi       = {10.18653/2026.realm-1.45},
  url       = {https://aclanthology.org/2026.realm-1.45/}
}
```

Siddharth Vohra, svohra@andrew.cmu.edu
