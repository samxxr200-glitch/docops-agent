# Error analysis

Where the default retriever (hybrid + page dedup) goes wrong on the 121 answerable questions
in `evals/questions.jsonl`, from `evals/results/retrieval-20261219-190755.json`.

97 questions get the right page at rank 1. The other 24 fall into the groups below. I sorted
them by reading each question next to the page that outranked the right one, so the grouping is
my judgment, not a metric. The case ids are real, so you can check any of them.

| Group | Count | Cases |
|---|---|---|
| A. Another page is a fair answer too | 7 | q028, q036, q063, q072, q074, q085, q115 |
| B. A short "hub" page wins on shared words | 5 | q001, q029, q061, q066, q113 |
| C. Neighboring pages with overlapping vocabulary | 8 | q003, q008, q011, q048, q052, q054, q073, q120 |
| D. The right page is not in the top 5 | 3 | q006, q038, q102 |
| (rank 3 and unexplained by the groups above) | 1 | q100 |

## A. Another page is a fair answer too (7)

The label names one page, and the retriever returned a different page that also answers the
question. Examples: *"How can I access the raw Request object?"* returns `reference/request.md`
(the API reference) above `advanced/using-request-directly.md`; *"How do I configure environment
variables?"* returns `advanced/settings.md` above `environment-variables.md`. These are partly
a labeling problem: with one `expected_docs` entry, a correct alternative counts as a miss. The
fix is more tolerant labels, not a better retriever. I have not relabeled them, because changing
labels after seeing the results would flatter the score.

## B. Short hub pages win on shared words (5)

Pages like `advanced/strict-content-type.md`, `tutorial/frontend.md`, `how-to/general.md`,
`ai-development.md` and `advanced/index.md` are short and mention generic words ("JSON",
"HTML", "run", "features"). BM25 rewards that. Example: *"How do I accept a JSON body in a POST
endpoint?"* ranks `strict-content-type.md` first and `body.md` second. The right page is still
in the top 5 in every case here, which is why recall@5 stays high while hit@1 is only 0.80.
This is the cost of hybrid search I accepted (dense-only hit@1 is 0.843).

## C. Neighboring pages with overlapping vocabulary (8)

Neighboring pages that teach the same mechanism for different inputs: path vs query parameters
(q008, q011), body models vs form models (q003, q120), HTTP basic auth vs "no credentials"
(q073), and startup/shutdown in `deployment/concepts.md` vs `advanced/lifespan.md` (q048). The embedding sees "a pydantic model, fields, validation" and cannot tell them apart.
All eight still land in the top 5.

## D. The right page is not in the top 5 (3)

These are the real retrieval failures.

- **q006** *"Can a request body be a plain list of objects?"* The answer is a short subsection
  ("Bodies of pure lists") inside `body-nested-models.md`. The question shares no distinctive
  words with it, so `body.md` wins.
- **q038** *"How do I run a dependency for every endpoint, like checking an API key?"* The docs
  call this "global dependencies" and "dependencies in the path operation decorator"; the
  question never uses either phrase. `tutorial/frontend.md` and `security/first-steps.md` won on
  "API" and "endpoint".
- **q102** *"How do I run startup and shutdown events in my tests?"* The page is titled
  "Testing Lifespan Events". The retriever found `advanced/lifespan.md` (so the topic was
  right) but ranked `async-tests.md` and `tutorial/testing.md` above the specific page.

Common thread: **vocabulary mismatch** between how a developer phrases the problem and how the
docs name the feature ("every endpoint" vs "global dependencies", "events" vs "lifespan").

## What I would try next (not tried yet)

These are hypotheses, not results.

1. **Query rewriting** with the LLM, to restate a question in the docs' vocabulary before
   retrieval. This targets group D directly. It adds an LLM call to every request, so it would
   have to earn its cost on this eval.
2. **A length prior** that down-weights very short pages in fusion. This targets group B, but
   short pages are sometimes the right answer, so it could easily hurt.
3. **Looser labels** (`expected_docs` listing every acceptable page) for group A. This changes
   the measurement, not the system, so I'd do it once, up front, and say so.

## Caveats

- 121 questions is small; one question is 0.8 points of hit@1.
- I wrote both the questions and the labels, so they carry my phrasing and my idea of the
  "right" page. A better test would be questions from real users, which is what the app's
  feedback loop (`evals/feedback_to_cases.py`) is meant to collect.
