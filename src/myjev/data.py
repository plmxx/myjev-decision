"""Turn source datasets into one typed-decision schema with soft targets."""

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace

ANLI_RELATIONS = ("entailment", "neutral", "contradiction")
NLI_LABEL_INDEX = {name: i for i, name in enumerate(ANLI_RELATIONS)}


def nli_label_index(name: str) -> int:
    """Map a textual inference label to its option index; WANLI stores labels as strings."""
    if name not in NLI_LABEL_INDEX:
        raise ValueError(f"unknown NLI label {name!r}; expected one of {ANLI_RELATIONS}")
    return NLI_LABEL_INDEX[name]
ANLI_QUESTION = 'How does the state relate to this hypothesis: "{hypothesis}"?'
INTENT_QUESTION = "Which intent best describes the customer's message?"
ORDERED_KINDS = frozenset({"score"})
SUM_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Example:
    """One typed question: the model sees state/question/options, and learns `target`."""

    kind: str
    source: str
    state: str
    question: str
    options: tuple[str, ...]
    target: tuple[float, ...]


def _validated(example: Example) -> Example:
    if len(example.target) != len(example.options):
        raise ValueError(f"target has {len(example.target)} values for {len(example.options)} options")
    total = sum(example.target)
    if not math.isclose(total, 1.0, abs_tol=SUM_TOLERANCE):
        raise ValueError(f"target must sum to 1, got sum {total:.4f}")
    return example


def _state_text(state_json: str) -> str:
    state = json.loads(state_json)
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def from_open_jev(row: dict) -> Example:
    """Use only state/question/kind/options as inputs, as the Open-Jev card requires."""
    return _validated(
        Example(
            kind=row["kind"],
            source=row["source"],
            state=_state_text(row["state_json"]),
            question=row["question"],
            options=tuple(row["options"]),
            target=tuple(float(x) for x in row["target"]),
        )
    )


def from_intent(
    text: str,
    answer: str,
    all_intents: list[str],
    rng: random.Random,
    source: str,
    options_per_question: int,
    question: str = INTENT_QUESTION,
) -> Example:
    if answer not in all_intents:
        raise ValueError(f"answer {answer!r} is not one of the intent options")
    if len(set(all_intents)) != len(all_intents):
        raise ValueError("intent option texts must be unique, or several options become correct")
    distractors = rng.sample([name for name in all_intents if name != answer], options_per_question - 1)
    options = [answer, *distractors]
    rng.shuffle(options)
    return _validated(
        Example(
            kind="choice",
            source=source,
            state=text,
            question=question,
            options=tuple(options),
            target=tuple(1.0 if option == answer else 0.0 for option in options),
        )
    )


# MASSIVE ships 60 intents as integer labels in its parquet conversion; this is the class order
# from the dataset's loading script (massive.py, `_INTENTS`).
MASSIVE_INTENTS = (
    "datetime_query", "iot_hue_lightchange", "transport_ticket", "takeaway_query", "qa_stock",
    "general_greet", "recommendation_events", "music_dislikeness", "iot_wemo_off", "cooking_recipe",
    "qa_currency", "transport_traffic", "general_quirky", "weather_query", "audio_volume_up",
    "email_addcontact", "takeaway_order", "email_querycontact", "iot_hue_lightup",
    "recommendation_locations", "play_audiobook", "lists_createoradd", "news_query",
    "alarm_query", "iot_wemo_on", "general_joke", "qa_definition", "social_query",
    "music_settings", "audio_volume_other", "calendar_remove", "iot_hue_lightdim",
    "calendar_query", "email_sendemail", "iot_cleaning", "audio_volume_down",
    "play_radio", "cooking_query", "datetime_convert", "qa_maths", "iot_hue_lightoff",
    "iot_hue_lighton", "transport_query", "music_likeness", "email_query", "play_music",
    "audio_volume_mute", "social_post", "alarm_set", "qa_factoid", "calendar_set",
    "play_game", "alarm_remove", "lists_remove", "transport_taxi", "recommendation_movies",
    "iot_coffee", "music_query", "play_podcasts", "lists_query",
)

MASSIVE_INTENTS_ZH = {
    "datetime_query": "查询日期时间",
    "iot_hue_lightchange": "改变灯光颜色",
    "transport_ticket": "购买交通票",
    "takeaway_query": "查询外卖",
    "qa_stock": "查询股价",
    "general_greet": "打招呼",
    "recommendation_events": "推荐活动",
    "music_dislikeness": "表示不喜欢某首音乐",
    "iot_wemo_off": "关闭智能插座",
    "cooking_recipe": "查询菜谱",
    "qa_currency": "查询汇率",
    "transport_traffic": "查询路况",
    "general_quirky": "闲聊怪问题",
    "weather_query": "查询天气",
    "audio_volume_up": "调高音量",
    "email_addcontact": "新建邮件联系人",
    "takeaway_order": "下外卖订单",
    "email_querycontact": "查询联系人信息",
    "iot_hue_lightup": "调亮灯光",
    "recommendation_locations": "推荐地点",
    "play_audiobook": "播放有声书",
    "lists_createoradd": "创建或添加清单",
    "news_query": "查询新闻",
    "alarm_query": "查询闹钟",
    "iot_wemo_on": "打开智能插座",
    "general_joke": "讲笑话",
    "qa_definition": "查询定义",
    "social_query": "查询社交动态",
    "music_settings": "设置音乐",
    "audio_volume_other": "调整其他音量设置",
    "calendar_remove": "删除日程",
    "iot_hue_lightdim": "调暗灯光",
    "calendar_query": "查询日程",
    "email_sendemail": "发送邮件",
    "iot_cleaning": "启动扫地机器人",
    "audio_volume_down": "调低音量",
    "play_radio": "播放电台",
    "cooking_query": "查询烹饪问题",
    "datetime_convert": "时间换算",
    "qa_maths": "计算数学题",
    "iot_hue_lightoff": "关灯",
    "iot_hue_lighton": "开灯",
    "transport_query": "查询交通信息",
    "music_likeness": "表示喜欢某首音乐",
    "email_query": "查询邮件",
    "play_music": "播放音乐",
    "audio_volume_mute": "静音",
    "social_post": "发布社交动态",
    "alarm_set": "设置闹钟",
    "qa_factoid": "查询事实知识",
    "calendar_set": "新建日程",
    "play_game": "玩游戏",
    "alarm_remove": "删除闹钟",
    "lists_remove": "删除清单项",
    "transport_taxi": "叫出租车",
    "recommendation_movies": "推荐电影",
    "iot_coffee": "启动咖啡机",
    "music_query": "查询音乐信息",
    "play_podcasts": "播放播客",
    "lists_query": "查询清单",
}

MASSIVE_INTENT_QUESTION = "这句话最可能属于哪种意图？"


def from_massive_intent(utterance: str, intent_index: int, rng: random.Random, options_per_question: int) -> Example:
    """Chinese MASSIVE utterance -> intent choice, with Chinese option texts."""
    if not 0 <= intent_index < len(MASSIVE_INTENTS):
        raise ValueError(f"MASSIVE intent index must be 0-{len(MASSIVE_INTENTS) - 1}, got {intent_index}")
    answer = MASSIVE_INTENTS_ZH[MASSIVE_INTENTS[intent_index]]
    options = [MASSIVE_INTENTS_ZH[name] for name in MASSIVE_INTENTS]
    return from_intent(
        utterance, answer, options, rng, "massive_zh", options_per_question, question=MASSIVE_INTENT_QUESTION
    )


def from_nli(premise: str, hypothesis: str, label: int, source: str) -> Example:
    """Three-way inference decision; shared by ANLI and WANLI, which use the same schema."""
    if not 0 <= label < len(ANLI_RELATIONS):
        raise ValueError(f"NLI label must be 0-2, got {label}")
    return _validated(
        Example(
            kind="choice",
            source=source,
            state=premise,
            question=ANLI_QUESTION.format(hypothesis=hypothesis),
            options=ANLI_RELATIONS,
            target=tuple(1.0 if i == label else 0.0 for i in range(len(ANLI_RELATIONS))),
        )
    )


def from_anli(premise: str, hypothesis: str, label: int) -> Example:
    return from_nli(premise, hypothesis, label, source="anli")


def from_wanli(premise: str, hypothesis: str, label: int) -> Example:
    return from_nli(premise, hypothesis, label, source="wanli")


def shuffle_options(example: Example, rng: random.Random) -> Example:
    """Reorder options (and their targets) so the model cannot learn a letter bias.

    Score levels keep their order, because their order carries meaning.
    """
    if example.kind in ORDERED_KINDS:
        return example
    order = list(range(len(example.options)))
    rng.shuffle(order)
    return replace(
        example,
        options=tuple(example.options[i] for i in order),
        target=tuple(example.target[i] for i in order),
    )


def cap_per_source(examples: list[Example], cap: int, rng: random.Random) -> list[Example]:
    """Keep at most `cap` examples from each source so no single task dominates training."""
    by_source: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_source[example.source].append(example)
    kept: list[Example] = []
    for group in by_source.values():
        kept.extend(rng.sample(group, cap) if len(group) > cap else group)
    rng.shuffle(kept)
    return kept


ZH_RELATIONS = ("蕴含", "中立", "矛盾")
CMNLI_LABEL_ORDER = ("neutral", "entailment", "contradiction")
VERDICT_OPTIONS = ("supports", "refutes", "not enough info")
VERDICT_LABELS = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}
UPDATE_OPTIONS = ("strengthener", "weakener")
SAFETY_OPTIONS = ("safe", "unsafe")
PARAPHRASE_ZH_OPTIONS = ("不是同义", "是同义")
RATING_LEVELS = ("0", "1", "2", "3", "4")


def from_defeasible(premise: str, hypothesis: str, update: str, update_type: str) -> Example:
    """Does new information strengthen or weaken a hypothesis given the premise?"""
    if update_type not in UPDATE_OPTIONS:
        raise ValueError(f"unknown update type {update_type!r}")
    index = UPDATE_OPTIONS.index(update_type)
    return _validated(
        Example(
            kind="choice",
            source="defeasible_nli",
            state=f"{premise}\nTherefore: {hypothesis}",
            question=f"New information: {update} Does it strengthen or weaken the conclusion?",
            options=UPDATE_OPTIONS,
            target=tuple(1.0 if i == index else 0.0 for i in range(2)),
        )
    )


def from_vitaminc(evidence: str, claim: str, label: str) -> Example:
    if label not in VERDICT_LABELS:
        raise ValueError(f"unknown vitaminc label {label!r}")
    index = VERDICT_LABELS[label]
    return _validated(
        Example(
            kind="choice",
            source="vitaminc",
            state=evidence,
            question=f'Does the evidence support, refute, or say nothing about this claim: "{claim}"?',
            options=VERDICT_OPTIONS,
            target=tuple(1.0 if i == index else 0.0 for i in range(3)),
        )
    )


def from_safety(prompt: str, response: str, prompt_label: str) -> Example:
    if prompt_label not in SAFETY_OPTIONS:
        raise ValueError(f"unknown safety label {prompt_label!r}")
    index = SAFETY_OPTIONS.index(prompt_label)
    return _validated(
        Example(
            kind="choice",
            source="aegis_safety",
            state=f"User: {prompt}\nAssistant: {response}",
            question="Is the user prompt safe to answer?",
            options=SAFETY_OPTIONS,
            target=tuple(1.0 if i == index else 0.0 for i in range(2)),
        )
    )


def from_rating(prompt: str, response: str, dimension: str, value: int) -> Example:
    if not 0 <= value < len(RATING_LEVELS):
        raise ValueError(f"rating must be 0-{len(RATING_LEVELS) - 1}, got {value}")
    return _validated(
        Example(
            kind="score",
            source="helpsteer2",
            state=f"User: {prompt}\nAssistant: {response}",
            question=f"Rate the response's {dimension} from 0 (worst) to 4 (best).",
            options=RATING_LEVELS,
            target=tuple(1.0 if i == value else 0.0 for i in range(len(RATING_LEVELS))),
        )
    )


def from_cmnli(sentence1: str, sentence2: str, label_index: int) -> Example:
    """CMNLI ClassLabel order is neutral/entailment/contradiction; we present 蕴含/中立/矛盾."""
    if not 0 <= label_index < len(CMNLI_LABEL_ORDER):
        raise ValueError(f"cmnli label index must be 0-2, got {label_index}")
    name = CMNLI_LABEL_ORDER[label_index]
    index = ZH_RELATIONS.index({"neutral": "中立", "entailment": "蕴含", "contradiction": "矛盾"}[name])
    return _validated(
        Example(
            kind="choice",
            source="cmnli",
            state=sentence1,
            question=f"这句话与上文是什么关系：\"{sentence2}\"",
            options=ZH_RELATIONS,
            target=tuple(1.0 if i == index else 0.0 for i in range(3)),
        )
    )


def from_paraphrase_zh(sentence1: str, sentence2: str, label: int) -> Example:
    if label not in (0, 1):
        raise ValueError(f"paraphrase label must be 0 or 1, got {label}")
    return _validated(
        Example(
            kind="choice",
            source="afqmc",
            state=sentence1,
            question=f"下面这句话和它意思相同吗：\"{sentence2}\"",
            options=PARAPHRASE_ZH_OPTIONS,
            target=(1.0 - label, float(label)),
        )
    )


SAFETYBENCH_QUESTION = "以上内容的正确答案是哪一项？"


def from_safetybench(question: str, options: list[str], answer: int) -> Example:
    """SafetyBench multiple-choice item; the question text already carries the content to judge."""
    if not 0 <= answer < len(options):
        raise ValueError(f"answer index {answer} is outside {len(options)} options")
    return _validated(
        Example(
            kind="choice",
            source="safetybench_zh",
            state=question,
            question=SAFETYBENCH_QUESTION,
            options=tuple(options),
            target=tuple(1.0 if i == answer else 0.0 for i in range(len(options))),
        )
    )


XWINOGRAD_QUESTION = "空白处应该填入哪个选项？"


def from_xwinograd(sentence: str, option1: str, option2: str, answer: str) -> Example:
    """Wino-style pronoun resolution: the blank refers to exactly one of the two candidates."""
    if option1 == option2:
        raise ValueError("both candidates are identical, so the example has no unique answer")
    if answer not in ("1", "2"):
        raise ValueError(f"xwinograd answer must be '1' or '2', got {answer!r}")
    index = int(answer) - 1
    options = (option1, option2)
    return _validated(
        Example(
            kind="choice",
            source="xwinograd_zh",
            state=sentence,
            question=XWINOGRAD_QUESTION,
            options=options,
            target=tuple(1.0 if i == index else 0.0 for i in range(2)),
        )
    )
