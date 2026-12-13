from __future__ import annotations

import re
import unicodedata
from calendar import month_abbr, monthrange
from collections.abc import Callable, Iterator
from datetime import date, datetime, time, timedelta, timezone
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


_DAYS = {"前天": -2, "昨天": -1, "今天": 0, "明天": 1, "后天": 2}
_DAY_PARTS = {
    "凌晨": (0, 6), "清早": (6, 9), "早晨": (6, 9), "早上": (6, 9), "上午": (6, 12),
    "中午": (11, 13), "下午": (12, 18), "傍晚": (17, 19), "晚上": (18, 24), "夜里": (18, 24),
}
DAY_PART = re.compile("|".join(_DAY_PARTS))
_WEEKS = {"上上周": -2, "上周": -1, "本周": 0, "下周": 1, "下下周": 2}
_MONTHS = {key[:-1] + "月": offset for key, offset in _WEEKS.items()}
_YEARS = {"前年": -2, "去年": -1, "今年": 0, "明年": 1, "后年": 2}
_WEEKDAYS = "一二三四五六日"
_CHINESE_DIGITS = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2}
_UNITS = {"十": 10, "百": 100, "千": 1000}
_CHINESE_NUMERALS = _CHINESE_DIGITS.keys() | _UNITS.keys()
_NUMERALS = re.compile(r"[零〇一二两三四五六七八九十百千]+(?=年|个?月|日|号|个?[天周])")
_ABSOLUTE = re.compile(r"(?:(?P<year>[0-9]{4}年|[前去今明后]年))?(?P<month>[0-9]{1,2})月(?:(?P<day>[0-9]{1,2})日)?")
_ISO_DATE = re.compile(r"(?:([0-9]{4})[-/])?([0-9]{1,2})[-/]([0-9]{1,2})")
_ROLLING = re.compile(r"(最近|过去|近|未来|接下来)([1-9][0-9]{0,2})(个?[天周]|个月)")
_ENGLISH_DATE_WORDS = {
    "day before yesterday": "前天", "day after tomorrow": "后天",
    "yesterday": "昨天", "today": "今天", "tomorrow": "明天",
    "last": "上", "this": "本", "next": "下", "week": "周", "month": "月",
    "before": "早于", "after": "晚于", "by": "截至", "since": "起于",
    "from": "从", "to": "到", "through": "到", "until": "截至",
} | dict(zip(("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
             ("周" + d for d in _WEEKDAYS)))
_ENGLISH_WORD = re.compile(r"\b(?:" + "|".join(_ENGLISH_DATE_WORDS) + r")\b")
_PREFIXES = ("截止到", "截至", "截止", "早于", "晚于", "起于", "直到")
_SUFFIXES = {
    "及以前": "截至", "及以后": "起于", "为止": "截至", "截止": "截至",
    "以前": "早于", "之前": "早于", "以后": "晚于", "之后": "晚于", "过后": "晚于",
    "开始": "起于", "算起": "起于", "以来": "起于", "前": "早于", "后": "晚于", "起": "起于",
}


class UnrecognizedCalendarDate(ValueError):
    """The selected text did not contain a supported calendar date."""


class CalendarMention(NamedTuple):
    offset: int
    end_offset: int
    start: datetime | None
    end: datetime | None


def search_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError(f"Unknown search timezone: {name}") from exc


def search_bound(raw: str | None, zone: ZoneInfo, *, upper: bool) -> datetime | None:
    if raw is None:
        return None
    raw = raw.strip()
    if len(raw) == 10:
        dt = datetime.combine(date.fromisoformat(raw), time.max if upper else time.min, zone)
    else:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=zone)
    return dt.astimezone(timezone.utc)


def search_range(start: str | None, end: str | None, zone: ZoneInfo) -> tuple[datetime | None, datetime | None]:
    lower = search_bound(start, zone, upper=False)
    upper = search_bound(end, zone, upper=True)
    if lower and upper and lower > upper:
        raise ValueError("Invalid search time range")
    return lower, upper


def _decimal(value: re.Match[str]) -> str:
    digits = value[0]
    if all(char in _CHINESE_DIGITS for char in digits):
        return "".join(str(_CHINESE_DIGITS[char]) for char in digits)
    total = 0
    digit = None
    for char in digits:
        if char in _UNITS:
            total += (1 if digit is None else digit) * _UNITS[char]
            digit = None
        else:
            digit = _CHINESE_DIGITS[char]
    return str(total + (digit or 0))


def _canonical_span(expression: str) -> str:
    text = unicodedata.normalize("NFKC", expression).casefold().strip()
    if re.search("[a-z]", text):
        text = re.sub(r"\b(?:the )?(?:rest|remainder) of this (week|month)\b", r"today to this \1", text)
        text = re.sub(r"\bfrom (.+) until (.+)", r"from \1 to \2", text)
        text = re.sub(r"\b(past|last|next) ([1-9][0-9]{0,2}) (days?|weeks?)\b",
                      lambda m: ("未来" if m[1] == "next" else "最近") + m[2] + ("天" if m[3].startswith("day") else "周"), text)
        if month := re.fullmatch(r"([a-z]{3})\.? ([0-9]{1,2})(?:, ([0-9]{4}))?", text):
            months = [name.casefold() for name in month_abbr]
            if month[1] in months[1:]:
                return (f"{month[3]}年" if month[3] else "") + f"{months.index(month[1])}月{month[2]}日"
        text = re.sub(r"'s$", "", text)
        text = _ENGLISH_WORD.sub(lambda m: _ENGLISH_DATE_WORDS[m[0]], text)
        text = re.sub(r"[’']s$", "", text)
    text = re.sub(r"\s+", "", text).replace("礼拜", "周").replace("星期", "周")
    text = re.sub(r"(上|下|本|这)(?:一个|一|个)?(?=周|月)", lambda m: "本" if m[1] == "这" else m[1], text)
    text = re.sub(r"再([上下])(?=周|月)", r"\1\1", text)
    text = re.sub(r"周的?周", "周", text)
    text = re.sub(r"([昨今明])日", r"\1天", text)
    text = re.sub(r"([昨今明])(晚|夜|早[晨上]?)", lambda m: m[1] + ("天早上" if m[2][0] == "早" else "天晚上"), text)
    text = re.sub(r"([昨今明])儿个?", r"\1天", text)
    text = _NUMERALS.sub(_decimal, text)
    text = re.sub(r"(?<=[0-9])号", "日", text)
    text = re.sub(r"月份(?=[^0-9]|$)", "月", text)
    text = re.sub(r"(?:一直|算起|开始)(?=[到至])", "", text)
    text = text.replace("今明2天", "今天到明天")
    return text.removeprefix("在").removesuffix("之间").removesuffix("之内").removesuffix("当天")


def _month(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, monthrange(year, month)[1])


def _point(value: str, today: date, inherited: date | None = None) -> tuple[date, date]:
    if value in _DAYS:
        day = today + timedelta(days=_DAYS[value])
        return day, day
    if value in _YEARS or re.fullmatch(r"[0-9]{4}年", value):
        year = today.year + _YEARS[value] if value in _YEARS else int(value[:-1])
        return date(year, 1, 1), date(year, 12, 31)
    if value == "元旦":
        day = date(today.year + int(today > date(today.year, 1, 1)), 1, 1)
        return day, day
    if match := re.fullmatch(r"([1-9][0-9]{0,2})天([前后])", value):
        day = today + timedelta(days=int(match[1]) * (-1 if match[2] == "前" else 1))
        return day, day
    if match := re.fullmatch(r"((?:上上|上|本|下|下下)?周)([一二三四五六日天末1-7])?", value):
        if match[1] == "周" and match[2] is None:
            raise UnrecognizedCalendarDate("A bare week unit has no calendar anchor")
        monday = today + timedelta(days=7 * _WEEKS.get(match[1], 0) - today.weekday())
        weekday = match[2]
        if weekday and weekday != "末":
            offset = int(weekday) - 1 if weekday.isascii() else _WEEKDAYS.index(weekday.replace("天", "日"))
            day = monday + timedelta(days=offset)
            return day, day
        return monday + timedelta(days=5 if weekday else 0), monday + timedelta(days=6)
    month_key = value.removesuffix("底").removesuffix("末")
    if match := re.fullmatch(r"((?:上上|上|本|下|下下)月)(?:([0-9]{1,2})日)?", month_key):
        year, month = divmod(today.year * 12 + today.month - 1 + _MONTHS[match[1]], 12)
        if match[2]:
            day = date(year, month + 1, int(match[2]))
            return day, day
        first, last = _month(year, month + 1)
        return (first, last) if month_key == value else (last, last)
    if match := _ROLLING.fullmatch(value):
        forward = match[1] in ("未来", "接下来")
        size = int(match[2])
        if match[3] == "个月":
            # Include today and exclude the anniversary, clamped to the target month's last day.
            year, month = divmod(today.year * 12 + today.month - 1 + (size if forward else -size), 12)
            edge = date(year, month + 1, min(today.day, monthrange(year, month + 1)[1]))
            width = abs((edge - today).days)
        else:
            width = size * (7 if match[3].endswith("周") else 1)
        span = timedelta(days=width - 1)
        return (today, today + span) if forward else (today - span, today)

    year = inherited.year if inherited is not None else today.year
    if match := _ISO_DATE.fullmatch(value):
        if match[1] is None and value.find("/") < 0:
            raise UnrecognizedCalendarDate("A short numeric date requires a slash")
        day = date(int(match[1]) if match[1] else year, int(match[2]), int(match[3]))
        return day, day
    if match := _ABSOLUTE.fullmatch(month_key):
        if name := match["year"]:
            year = today.year + _YEARS[name] if name in _YEARS else int(name[:-1])
        month = int(match["month"])
        if match["day"] is None:
            first, last = _month(year, month)
            return (first, last) if month_key == value else (last, last)
        day = date(year, month, int(match["day"]))
        return day, day
    if match := re.fullmatch(r"([0-9]{1,2})日", value):
        day = date(year, (inherited or today).month, int(match[1]))
        return day, day
    raise UnrecognizedCalendarDate("Unrecognized calendar date")


def _interval(value: str, today: date) -> tuple[date | None, date | None]:
    for prefix in _PREFIXES:
        if value.startswith(prefix):
            first, last = _point(value[len(prefix):], today)
            if prefix == "起于":
                return first, None
            if prefix == "晚于":
                return last + timedelta(days=1), None
            return None, first - timedelta(days=1) if prefix == "早于" else last

    endpoint = value.removeprefix("从").removeprefix("自")
    span = re.split(r"[到至~—–]", endpoint, maxsplit=1)
    if len(span) == 2:
        first, _ = _interval(span[0], today)
        if first is None:
            raise UnrecognizedCalendarDate("Calendar range has no starting point")
        end = span[1].removesuffix("为止")
        _, last = _point(end, today, first)
        inherited_year = _ABSOLUTE.fullmatch(end)
        if last < first and inherited_year and inherited_year["year"] is None and last.month < first.month:
            _, last = _point(end, today, date(first.year + 1, 1, 1))
        return first, last

    # A relative date such as 3天前 is a date point before it is a possible bound.
    try:
        first, last = _point(endpoint, today)
    except UnrecognizedCalendarDate:
        for suffix, prefix in _SUFFIXES.items():
            if endpoint.endswith(suffix):
                return _interval(prefix + endpoint[:-len(suffix)], today)
        raise
    return first, last if endpoint == value else None


def quoted_calendar_spans(query: str, quote: str) -> Iterator[str]:
    left, _, right = query.partition(quote)
    prefixes = "|".join(_PREFIXES) + r"|从|自|\b(?:the\s+)?(?:rest|remainder) of"
    modifier = re.search(rf"(?:{prefixes})\s*$", left, re.I)
    suffix = next((end for end in _SUFFIXES if right.startswith(end)), "")
    if modifier or suffix:
        yield (modifier[0] if modifier else "") + quote + suffix
    yield quote
    # Allow trailing narration after a calendar token without trimming a partial date.
    for end in range(len(quote) - 1, 0, -1):
        if (quote[end - 1] in "天早晚夜日号周月底末起前后" and not quote[end].isdigit()
                and quote[end] not in "零〇一二两三四五六七八九十百千年月日号"):
            yield quote[:end]


def resolve_calendar(expression: str, zone: ZoneInfo, *, now: datetime | None = None) -> tuple[datetime | None, datetime | None]:
    """Interpret a quoted date span in the caller's calendar."""
    today = (now or datetime.now(zone)).astimezone(zone).date()
    text = _canonical_span(expression)
    part = DAY_PART.search(text)
    if part:
        if part.end() != len(text):
            raise UnrecognizedCalendarDate("Expected a day followed by a time of day")
        first, last = _interval(text[:part.start()], today)
        if last is None or (first != last and not text.startswith(("截止", "截至", "直到"))):
            raise UnrecognizedCalendarDate("A time of day requires one calendar day")
        start_hour, end_hour = _DAY_PARTS[part[0]]
        midnight = datetime.combine(last, time.min, zone)
        start = midnight.replace(hour=start_hour) if first else None
        end = midnight + timedelta(hours=end_hour, microseconds=-1)
        return start, end
    spans = [_interval(part, today) for part in text.split(",")]
    starts = [first for first, _ in spans if first is not None]
    ends = [last for _, last in spans if last is not None]
    if len(spans) > 1 and (len(spans) != 2 or len(starts) != 1 or len(ends) != 1):
        raise ValueError("Ambiguous calendar range")
    return (datetime.combine(max(starts), time.min, zone) if starts else None,
            datetime.combine(min(ends), time.max, zone) if ends else None)


def calendar_mentions(
    text: str, resolve: Callable[[str], tuple[datetime | None, datetime | None]],
) -> list[CalendarMention]:
    """Find complete, non-overlapping mentions accepted by the calendar parser."""
    mentions = []
    covered = 0
    for offset, char in enumerate(text):
        if offset < covered or not char.isalnum():
            continue
        if offset and char.isascii() and text[offset - 1].isascii() and text[offset - 1].isalnum():
            continue
        for end in range(min(len(text), offset + 40), offset + 1, -1):
            if text[end - 1].isspace():
                continue
            if (end < len(text) and text[end - 1].isascii() and text[end - 1].isalnum()
                    and text[end].isascii() and text[end].isalnum()):
                continue
            try:
                start, stop = resolve(text[offset:end])
            except (ValueError, OverflowError):
                continue
            # In “上周一共”, 一 belongs to the quantity, not to the weekday.
            # Keep “周一共…” as Monday when the shorter prefix has no anchor.
            if text.startswith("一共", end - 1) and text[offset:end - 1].endswith(("周", "星期", "礼拜")):
                try:
                    start, stop = resolve(text[offset:end - 1])
                    end -= 1
                except (ValueError, OverflowError):
                    pass
            mentions.append(CalendarMention(offset, end, start, stop))
            covered = end
            break
    return mentions


def calendar_alternatives(
    text: str, resolve: Callable[[str], tuple[datetime | None, datetime | None]], primary: CalendarMention,
) -> tuple[CalendarMention, ...]:
    """Return nested readings ending at the same position with distinct calendar bounds."""
    options = [primary]
    bounds = {(primary.start, primary.end)}
    for offset in range(primary.offset + 1, primary.end_offset):
        char = text[offset]
        previous = text[offset - 1]
        if (not char.isalnum() or (char.isascii() and previous.isascii() and previous.isalnum())
                or (char in _CHINESE_NUMERALS and previous in _CHINESE_NUMERALS)):
            continue
        try:
            start, stop = resolve(text[offset:primary.end_offset])
        except (ValueError, OverflowError):
            continue
        if (start, stop) not in bounds:
            bounds.add((start, stop))
            options.append(CalendarMention(offset, primary.end_offset, start, stop))
    return tuple(options)
