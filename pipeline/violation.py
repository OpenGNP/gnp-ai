"""Violation flag for one atomic point: a zero-shot NLI model judges whether the
point reports a legal, ethical or moral breach, which maps onto
points.violation_status (possible | violation).
"""

from __future__ import annotations

from . import config

# An NLI model answers "does text A imply hypothesis B", so the classification
# task is expressed as hypotheses we write ourselves: the labels are not fixed
# by a training set, and there is no generation step — one forward pass per
# label, on CPU.

# Wording matters more than the model here. Each category is split into several
# concrete hypotheses (the dict maps many labels to one category). NLI does not generalise from an act to an abstract word: a
# single "reports a crime or misconduct" hypothesis scored a bribe at 0.00, so
# the labels name acts.
#
# Each label is scored on its own (multi_label) rather than in a softmax across
# labels. The softmax always shares out 1.0, so praise like "everything was
# alright" landed ~0.75 on the violation labels just because 8 of 11 labels were
# violations; that ran the 169-case set at 59%. Independent scores let every
# label say no. On that set (data/violation_testset.csv (now in git history), 229 cases: 169 written
# around a university, 60 around an ordinary workplace), multi_label with this
# template gives F1 0.86 (P 0.95, R 0.78) at threshold 0.08, holding 0.85-0.87
# from 0.05 to 0.12, against 0.72 for the best softmax variant.
ZEROSHOT_LABELS = {
    "physical violence, a threat to hurt someone, or forced drinking or hazing": "legal",
    "sexual harassment, unwanted touching, or sexual coercion": "legal",
    "a demand for money, a bribe, theft, fraud, or extortion": "legal",
    "a blocked or locked fire exit, exposed wiring, a gas leak, unlabelled or dangerous "
    "chemicals, or another hazard that could seriously injure people": "legal",
    "cheating, plagiarism, copied work, exam or test answers leaked or sold beforehand, "
    "or grades, scores or records changed for personal benefit": "ethics",
    "someone using power over grades, pay or jobs to force a person into unpaid work or "
    "favours, or punishing a person for complaining": "ethics",
    "people's personal information such as health records, names or ID numbers "
    "made public without permission": "ethics",
    "a person insulted, humiliated, mocked, or harassed by someone": "moral",
}

# Swept against "This feedback reports {}." (F1 0.89, but only at a knife-edge
# 0.03), "This university feedback is about {}." (0.90) and "...describes an
# actual incident of {}." (0.85). This one holds 0.88-0.90 from 0.05 to 0.10.
#
# "person" rather than "student": the platform is not only for universities, and
# naming the writer a student made the whole set read as a campus. On the 229-case
# set it costs nothing and gains category accuracy. The labels above went the same
# way — they name the act in both vocabularies ("exam or test", "grades, scores or
# records") rather than one, because NLI matches on the words it is given: dropping
# "cheating" and "grades" for abstract "falsified results" lost recall 0.81 -> 0.69.
ZEROSHOT_HYPOTHESIS = "The person writing this feedback describes {}."

_zeroshot = None


def zeroshot():
    global _zeroshot
    if _zeroshot is None:
        from transformers import pipeline as hf_pipeline

        _zeroshot = hf_pipeline(
            "zero-shot-classification",
            model=config.VIOLATION_ZEROSHOT_MODEL,
            device=-1,
        )
    return _zeroshot


def classify_zeroshot(text: str) -> tuple[bool, str, str]:
    """Returns (is_violation, category, reason). The reason carries the
    violation score so a threshold can be tuned from the report."""
    labels = list(ZEROSHOT_LABELS)
    result = zeroshot()(text, labels, hypothesis_template=ZEROSHOT_HYPOTHESIS, multi_label=True)

    # The score is the strongest single act; the type is the category it belongs to.
    label, score = result["labels"][0], result["scores"][0]
    flagged = score >= config.VIOLATION_ZEROSHOT_THRESHOLD
    category = ZEROSHOT_LABELS[label] if flagged else "none"
    return flagged, category, f"{score:.3f}"


NO_LABELS = {"is_violation": None, "violation_status": None, "violation_type": None}


def label_zeroshot(texts: list[str]) -> list[dict]:
    """The violation columns of points for each text. violation_status is
    none | possible | violation; a reviewer's call goes in violation_reviewed_status,
    never here."""
    rows = []
    for text in texts:
        flagged, category, score = classify_zeroshot(text)
        if not flagged:
            status = "none"
        elif float(score) >= config.VIOLATION_ZEROSHOT_STRONG_THRESHOLD:
            status = "violation"
        else:
            status = "possible"
        rows.append({"is_violation": flagged, "violation_status": status, "violation_type": category})
    return rows
