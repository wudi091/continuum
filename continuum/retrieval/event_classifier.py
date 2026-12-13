"""Learn a small operation classifier over a frozen, local sentence encoder."""

from collections.abc import Callable, Sequence
from threading import Lock
from typing import Literal

import numpy as np


Operation = Literal["latest", "earliest", "list", "count", "other"]


def _ordered_examples(*orders: str) -> tuple[str, ...]:
    # Counterfactual pairs keep location, tense and politeness from determining direction.
    frames = ("{}打卡", "{}我去打卡是在哪天", "我{}打卡是几点", "查一下{}打卡记录",
              "{}去打卡都干了啥呀", "打卡{}的具体时间", "请把{}的打卡给我看看",
              "还记得{}打卡做了什么吗", "打卡记录里{}的那条",
              "之前{}去打卡是哪天来着", "我到底{}打卡是什么时候", "你记得我{}打卡的日子吗")
    return tuple(frame.format(order) for order in orders for frame in frames)


# The compiler replaces each authorized event name with 打卡 before classification.
# These samples contain neither application identifiers nor private records.
_TRAINING: dict[Operation, tuple[str, ...]] = {
    "latest": (
        *_ordered_examples("上次", "最后一回", "最近那次"),
        "上次打卡是什么时候", "最近一条打卡记录", "我上回打卡具体做的什么",
        "给我看看最近打卡的内容", "前一次打卡几号来着", "最后一回打卡干了点啥",
        "刚过去的那次打卡是哪天", "离今天最近的一次打卡日期", "最近去打卡是什么时候的事",
        "我记不清上次去打卡都干了些什么了", "最近打卡的时候做的是哪几项", "上一笔打卡的详细情况",
        "我最近打卡的是哪个部位", "最后打卡是哪一天", "离现在最近的打卡",
        "我上一次打卡，做的哪些动作", "前一回打卡是啥时候呢", "上次打卡了什么",
        "最后一笔打卡是什么内容",
    ),
    "earliest": (
        *_ordered_examples("第一次", "头一回", "最早那次"),
        "首次打卡时间", "第一回打卡做过什么", "起初打卡的日期",
        "最早的打卡", "我是哪天开始打卡的", "第一次去打卡的情况",
        "头一回打卡是什么时候", "最开始那次打卡", "打卡最初的记录",
        "打卡的第一笔", "第一次打卡的具体内容", "打卡是从几号开始的",
        "最早那天去打卡了啥", "头一次打卡是几号",
    ),
    "count": (
        "打卡了多少回", "总计打卡多少次", "打卡次数是多少",
        "我去打卡几次了", "数一下打卡记录", "打卡有几条记录",
        "打卡总数", "一共几次打卡", "去打卡的次数有多少",
        "打卡过几趟", "帮我算算我打卡了几回", "打卡记录有多少笔",
    ),
    "list": (
        "把打卡记录列出来", "我都打卡了些什么", "查一下打卡历史",
        "给我打卡明细", "看看打卡清单", "有哪些打卡的记录",
        "全部打卡情况", "最近打卡都做过什么", "打卡的日子分别是哪几天",
        "我要所有打卡记录", "打卡都有哪些", "最近几回打卡的内容",
        "给我看看这段时间的打卡", "最近都打卡过哪几天", "列出近几次打卡情况",
    ),
    "other": (
        "打卡花了多少钱", "我打卡过吗", "上次打卡的地方在哪",
        "打卡后身体不舒服", "为什么打卡", "我上次打卡是跟谁一起的",
        "上回打卡都买了什么", "我在外地打卡过几次", "预约下次打卡",
        "我上一次打卡打破纪录了吗", "上回打卡用了多少时间", "上次去南京打卡是哪天",
        "打卡跟上次相比", "打卡计划", "打卡时间有变化吗",
        "最近没有打卡", "上次打卡是在周四吗", "办打卡的卡",
        "上次打卡有没有做到", "最近的打卡规定", "如何打卡",
        "打卡的证据", "上一次打卡有没练习过跳绳",
        "上回打卡在这个地方吗", "之前打卡过这个吗", "上次打卡是到几点", "上次打卡的那个人",
    ),
}


# An unseen content word may be a filter. Never let an operation score erase it.
_VOCABULARY = frozenset(
    "".join(text for op, group in _TRAINING.items() if op != "other" for text in group)
    + "请问可以吗能不能麻烦帮忙想知道告诉我一下回忆记得忘了翻找调出具体哪些项哪块部位几月日号来着呢啊呀吧啦哦嘛点这那时候离现在前最近最新"
)


class EventClassifier:
    """Fit a ridge head once per encoder, then predict with one embedding and a matrix product."""

    def __init__(self, encode: Callable[[Sequence[str]], np.ndarray]):
        self._encode = encode
        self._lock = Lock()
        self._weights: np.ndarray | None = None

    def _fit(self) -> np.ndarray:
        rows = self._encode([text for group in _TRAINING.values() for text in group])
        targets = np.eye(len(_TRAINING)).repeat([len(group) for group in _TRAINING.values()], axis=0)
        gram = rows @ rows.T
        # Solve in sample space. Encoder dimensions can be much larger than the training set.
        return rows.T @ np.linalg.solve(gram + 0.13 * np.eye(len(rows)), targets)

    def __call__(self, question: str) -> Operation:
        if not set(question).issubset(_VOCABULARY):
            return "other"
        with self._lock:
            if self._weights is None:
                self._weights = self._fit()
        scores = self._encode([question])[0] @ self._weights
        second, best = np.argsort(scores)[-2:]
        if scores[best] < 0.46 or scores[best] - scores[second] < 0.12:
            return "other"
        return tuple(_TRAINING)[best]
