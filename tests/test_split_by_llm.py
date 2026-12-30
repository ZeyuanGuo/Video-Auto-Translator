"""断句服务返回的内容不可信：多说的话要去掉，改动了原文的结果不能进字幕。"""

from types import SimpleNamespace

import pytest

from vat.asr import split
from vat.asr.split import _without_extra_talk, split_by_llm

SEGMENTS = ["あんまり感じないんだろうけど自然が多いとなんていうか", "人じゃない声や音を感じるの", "ギョギョ魚の声か", "人じゃない声や音?"]
TEXT = "".join(SEGMENTS)
GOOD = "あんまり感じないんだろうけど<br>自然が多いとなんていうか<br>人じゃない声や音を感じるの<br>ギョギョ魚の声か<br>人じゃない声や音?"
# 真实服务返回过的内容：思考过程混在正文前面
THINKING = ("**Formatting transcript subtitle breaks**\n\nI am carefully inserting line break tags into the raw "
            "transcript text without altering any of the original words.\n\n")


@pytest.fixture
def answers(monkeypatch):
    queue = []

    def call(**_):
        content = queue.pop(0) if len(queue) > 1 else queue[0]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr(split, "call_llm", call)
    return queue


def run(**options):
    return split_by_llm(TEXT, model="m", max_word_count_cjk=24, segments=SEGMENTS, **options)


@pytest.mark.parametrize("answer", [
    GOOD, THINKING + GOOD, "以下是断句后的结果，请查收：\n" + GOOD, GOOD + "\n以上内容没有改动任何原文，只插入了换行。",
])
def test_extra_talk_never_reaches_subtitles(answers, answer):
    answers.append(answer)
    assert run() == GOOD.split("<br>")


def test_original_sentences_are_kept_when_the_model_keeps_changing_the_text(answers):
    answers.append("I am sorry, I cannot help with that request.")
    assert run() == SEGMENTS


def test_empty_answers_keep_original_sentences(answers):
    answers.append("")
    assert run() == SEGMENTS


def test_slightly_long_sentences_are_still_accepted(answers):
    """内容没有问题、只是有的句子偏长时，仍按原来的设计接受最后的结果。"""
    answers.append("<br>".join(SEGMENTS))
    assert run(max_word_count_english=12) == SEGMENTS
    assert split_by_llm(TEXT, model="m", max_word_count_cjk=10, segments=["不该用到"]) == SEGMENTS


@pytest.mark.parametrize("original, result", [
    ("I am happy to see you.", "I am happy<br>to see you."),
    ("I am happy to see you.", "I'm happy<br>to see you!"),
    ("こんにちは", "「こんにちは」"),
])
def test_normal_answers_are_untouched(original, result):
    assert _without_extra_talk(original, result) == result


def test_thinking_in_the_same_language_is_removed():
    answer = "I am happy<br>to see you."
    assert _without_extra_talk("I am happy to see you.", f"**Refining** I am making sure it is right. {answer}") == answer
