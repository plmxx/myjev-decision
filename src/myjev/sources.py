"""Build the training mixture and the held-out evaluation sets from public datasets."""

import random
from dataclasses import dataclass

from datasets import load_dataset

from myjev.data import (
    Example,
    cap_per_source,
    from_anli,
    from_intent,
    from_massive_intent,
    from_open_jev,
    from_cmnli,
    from_defeasible,
    from_paraphrase_zh,
    from_rating,
    from_safety,
    from_safetybench,
    from_vitaminc,
    from_wanli,
    from_xwinograd,
    nli_label_index,
    shuffle_options,
)
from myjev.data import SAFETY_OPTIONS
from myjev.prompt import MAX_OPTIONS

OPEN_JEV = ("ZefanCai/Open-Jev", "release-v2-redistributable")
INTENT_OPTIONS = 8
# MASSIVE only ships a loading script on `main`, which datasets v5 refuses; the auto-converted
# parquet branch is the same data in files, and does not need the script.
MASSIVE_PARQUET = "hf://datasets/AmazonScience/massive@refs/convert/parquet/zh-CN/{split}/0000.parquet"


# Licenses that block selling the trained weights. `commercial=True` drops exactly these:
# ANLI (CC-BY-NC), VitaminC (CC-BY-SA), CLUE cmnli/afqmc (license not stated).
COMMERCIAL_EXCLUDED = frozenset({"facebook/anli", "tals/vitaminc", "clue/clue"})


def mixture_plan(config: "MixtureConfig") -> dict[str, int]:
    """Which sources contribute rows, and how many. Pure function so it is testable without network."""
    plan = {
        "open_jev_cap_per_source": config.open_jev_cap_per_source,
        "banking77": config.banking77,
        "clinc150": config.clinc150,
        "massive_zh": config.zh_intent,
        "wanli": config.wanli,
        "defeasible": config.defeasible,
        "safety": config.safety,
        "ratings": config.ratings,
    }
    if not config.commercial:
        plan.update({"anli": config.anli, "vitaminc": config.vitaminc, "cmnli": config.cmnli, "afqmc": config.afqmc})
    return {name: rows for name, rows in plan.items() if rows > 0}


@dataclass(frozen=True)
class MixtureConfig:
    open_jev_cap_per_source: int = 1500
    banking77: int = 3000
    clinc150: int = 3000
    zh_intent: int = 4000
    anli: int = 3000
    wanli: int = 8000
    defeasible: int = 4000
    vitaminc: int = 6000
    safety: int = 3000
    ratings: int = 3000
    cmnli: int = 6000
    afqmc: int = 4000
    commercial: bool = False
    seed: int = 0


def _humanize(label: str) -> str:
    return label.replace("_", " ").rstrip("?")


def _open_jev(split: str) -> list[Example]:
    rows = load_dataset(*OPEN_JEV, split=split)
    return [from_open_jev(row) for row in rows if len(row["options"]) <= MAX_OPTIONS]


def _intents(name: str, config: str | None, split: str, column: str, limit: int, rng: random.Random) -> list[Example]:
    rows = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    names = [_humanize(n) for n in rows.features[column].names]
    picked = rows.shuffle(seed=rng.randrange(2**31)).select(range(min(limit, len(rows))))
    source = name.split("/")[-1]
    return [from_intent(row["text"], names[row[column]], names, rng, source, INTENT_OPTIONS) for row in picked]


def _massive(split: str, limit: int, seed: int, offset: int = 0) -> list[Example]:
    """Chinese MASSIVE intent rows; the parquet branch stores intents as integer indices."""
    if limit <= 0:
        return []
    rows = load_dataset("parquet", data_files=MASSIVE_PARQUET.format(split=split), split="train")
    picked = rows.shuffle(seed=seed).select(range(offset, min(offset + limit, len(rows))))
    rng = random.Random(seed)
    return [from_massive_intent(row["utt"], row["intent"], rng, INTENT_OPTIONS) for row in picked]


def _safetybench(limit: int, seed: int) -> list[Example]:
    """SafetyBench publishes labels only for its dev split; the test labels stay on their server.

    The dev config loads as one row whose columns are the seven safety categories, each a list
    of items, so the rows have to be unpacked before they can become examples.
    """
    categories = load_dataset("thu-coai/SafetyBench", "dev", split="zh")
    row = categories[0]
    rows = [item for category in categories.column_names for item in row[category]]
    picked = random.Random(seed).sample(rows, min(limit, len(rows)))
    return [from_safetybench(item["question"], item["options"], item["answer"]) for item in picked]


def _xwinograd(limit: int, seed: int) -> list[Example]:
    rows = load_dataset("Muennighoff/xwinograd", "zh", split="test").shuffle(seed=seed)
    picked = [row for row in rows if row["option1"] != row["option2"]][:limit]
    return [from_xwinograd(row["sentence"], row["option1"], row["option2"], row["answer"]) for row in picked]


def _nli(dataset: str, split: str, limit: int, seed: int, source: str, converter, offset: int = 0, label_column: str = "label") -> list[Example]:
    rows = load_dataset(dataset, split=split).shuffle(seed=seed).select(range(offset, offset + limit))
    return [converter(row["premise"], row["hypothesis"], row[label_column]) for row in rows]


def _anli(split: str, limit: int, seed: int) -> list[Example]:
    return _nli("facebook/anli", split, limit, seed, "anli", from_anli)


def _wanli(split: str, limit: int, seed: int, offset: int = 0) -> list[Example]:
    # WANLI labels live in `gold` as strings ("entailment" / "neutral" / "contradiction"), and the
    # public repo has no dev split: calibration rows are carved out of the shuffled train split
    # AFTER the rows training uses, so training / calibration / test stay disjoint.
    return _nli(
        "alisawuffles/WANLI",
        split,
        limit,
        seed,
        "wanli",
        lambda premise, hypothesis, gold: from_wanli(premise, hypothesis, nli_label_index(gold)),
        offset=offset,
        label_column="gold",
    )


def _defeasible(split: str, limit: int, seed: int) -> list[Example]:
    rows = load_dataset("tasksource/defeasible-nli", "atomic", split=split).shuffle(seed=seed).select(range(limit))
    return [from_defeasible(r["Premise"], r["Hypothesis"], r["Update"], r["UpdateType"]) for r in rows]


def _vitaminc(split: str, limit: int, seed: int) -> list[Example]:
    rows = load_dataset("tals/vitaminc", split=split).shuffle(seed=seed).select(range(limit))
    return [from_vitaminc(r["evidence"], r["claim"], r["label"]) for r in rows]


AEGIS = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"


def _safety(split: str, limit: int, seed: int) -> list[Example]:
    rows = load_dataset(AEGIS, split=split).shuffle(seed=seed)
    rows = [r for r in rows if r["prompt_label"] in SAFETY_OPTIONS][:limit]
    return [from_safety(r["prompt"], r["response"], r["prompt_label"]) for r in rows]


def _safety_test(per_set: int, seed: int) -> list[Example]:
    """Aegis' own train/test share a couple of prompts; drop them so evaluation stays held-out."""
    seen = {row["prompt"] for row in load_dataset(AEGIS, split="train")}
    rows = load_dataset(AEGIS, split="test").shuffle(seed=seed)
    rows = [r for r in rows if r["prompt"] not in seen and r["prompt_label"] in SAFETY_OPTIONS][:per_set]
    return [from_safety(r["prompt"], r["response"], r["prompt_label"]) for r in rows]


def _ratings(split: str, limit: int, seed: int, offset: int = 0) -> list[Example]:
    rows = load_dataset("nvidia/HelpSteer2", split=split).shuffle(seed=seed)
    rows = rows.select(range(offset, min(offset + limit, len(rows))))
    out = []
    for row, dimension in zip(rows, ("helpfulness", "correctness") * (limit + 1)):
        out.append(from_rating(row["prompt"], row["response"], dimension, row[dimension]))
        if len(out) >= limit:
            break
    return out


def _cmnli(split: str, limit: int, seed: int, offset: int = 0) -> list[Example]:
    rows = load_dataset("clue/clue", "cmnli", split=split).shuffle(seed=seed)
    rows = rows.select(range(offset, offset + limit))
    return [from_cmnli(r["sentence1"], r["sentence2"], r["label"]) for r in rows]


def _afqmc(split: str, limit: int, seed: int, offset: int = 0) -> list[Example]:
    # shibing624/nli_zh ships a legacy loading script that datasets v5 rejects; clue/afqmc is
    # the same task (Chinese paraphrase, binary) in parquet form.
    rows = load_dataset("clue/clue", "afqmc", split=split).shuffle(seed=seed)
    rows = rows.select(range(offset, offset + limit))
    return [from_paraphrase_zh(r["sentence1"], r["sentence2"], r["label"]) for r in rows]


def training_mixture(config: MixtureConfig) -> list[Example]:
    rng = random.Random(config.seed)
    examples = cap_per_source(_open_jev("train"), config.open_jev_cap_per_source, rng)
    examples += _intents("PolyAI/banking77", None, "train", "label", config.banking77, rng)
    examples += _intents("clinc/clinc_oos", "plus", "train", "intent", config.clinc150, rng)
    examples += _massive("train", config.zh_intent, config.seed)
    if not config.commercial:
        examples += _anli("train_r3", config.anli, config.seed)
    examples += _wanli("train", config.wanli, config.seed)
    examples += _defeasible("train", config.defeasible, config.seed)
    if not config.commercial:
        examples += _vitaminc("train", config.vitaminc, config.seed)
    examples += _safety("train", config.safety, config.seed)
    examples += _ratings("train", config.ratings, config.seed)
    if not config.commercial:
        examples += _cmnli("train", config.cmnli, config.seed)
        examples += _afqmc("train", config.afqmc, config.seed)
    shuffled = [shuffle_options(e, rng) for e in examples]
    rng.shuffle(shuffled)
    return shuffled


def evaluation_sets(per_set: int, seed: int) -> dict[str, list[Example]]:
    """Held-out splits only; none of these rows are used for training."""
    rng = random.Random(seed + 1)
    open_test = cap_per_source(_open_jev("test"), max(1, per_set // 10), rng)[:per_set]
    open_ood = cap_per_source(_open_jev("ood"), max(1, per_set // 10), rng)[:per_set]
    return {
        "banking77_test": _intents("PolyAI/banking77", None, "test", "label", per_set, random.Random(seed)),
        "clinc150_test": _intents("clinc/clinc_oos", "plus", "test", "intent", per_set, rng),
        "massive_zh_test": _massive("test", per_set, seed),
        "xwinograd_zh": _xwinograd(per_set, seed),
        "safetybench_zh_dev": _safetybench(per_set, seed),
        "anli_r3_test": _anli("test_r3", min(per_set, 1200), seed),
        "wanli_test": _wanli("test", per_set, seed),
        "defnli_test": _defeasible("test", per_set, seed),
        "vitaminc_test": _vitaminc("test", per_set, seed),
        "safety_test": _safety_test(per_set, seed),
        "prefer_test": _ratings("validation", per_set, seed),
        "cmnli_val": _cmnli("validation", per_set, seed),
        "afqmc_val": _afqmc("validation", per_set, seed),
        "open_jev_test": open_test,
        "open_jev_ood": open_ood,
    }


def calibration_set(per_source: int, seed: int) -> list[Example]:
    """Rows for fitting the temperature: never trained on and disjoint from every test split.

    BANKING77 has no validation split, so its calibration rows come from the part of its
    train split that the training mixture did not sample.
    """
    rng = random.Random(seed + 2)
    open_cal = cap_per_source(_open_jev("calibration"), max(1, per_source // 8), rng)[:per_source]
    banking = _unused_banking77_train(per_source, seed, rng)
    clinc = _intents("clinc/clinc_oos", "plus", "validation", "intent", per_source, rng)
    massive = _massive("validation", per_source, seed)
    anli = _anli("dev_r3", min(per_source, 1200), seed)
    wanli = _wanli("train", per_source, seed, offset=MixtureConfig().wanli)
    # validation splits feed calibration where the test split feeds evaluation;
    # where validation is itself an eval set (cmnli/afqmc/prefer) use a train offset instead.
    defeasible = _defeasible("validation", per_source, seed)
    vitaminc = _vitaminc("validation", per_source, seed)
    safety = _safety("validation", per_source, seed)
    cmnli = _cmnli("train", per_source, seed, offset=MixtureConfig().cmnli)
    afqmc = _afqmc("train", per_source, seed, offset=MixtureConfig().afqmc)
    ratings = _ratings("train", per_source, seed, offset=MixtureConfig().ratings)
    return [*open_cal, *banking, *clinc, *massive, *anli, *wanli, *defeasible, *vitaminc, *safety, *cmnli, *afqmc, *ratings]


def _unused_banking77_train(limit: int, seed: int, rng: random.Random) -> list[Example]:
    used = {e.state for e in training_mixture(MixtureConfig(seed=seed)) if e.source == "banking77"}
    rows = load_dataset("PolyAI/banking77", split="train")
    names = [_humanize(n) for n in rows.features["label"].names]
    unused = [row for row in rows.shuffle(seed=seed + 3) if row["text"] not in used][:limit]
    return [from_intent(row["text"], names[row["label"]], names, rng, "banking77", INTENT_OPTIONS) for row in unused]
