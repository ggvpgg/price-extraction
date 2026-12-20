import re

NUMBER = r"\d+(?:[ \xa0\u202f]\d{3}(?!\d))*(?:[.,’']\d+)*"
WORDS = (
    r"один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"двенадцать|пятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|"
    r"семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|"
    r"шестьсот|семьсот|восемьсот|девятьсот|полтора|сотку|полтинник|тысячу|"
    r"тысяча|тыщу|миллион|лям|полмиллиона"
)
SCALE = r"тыс(?:яч[аиу]?)?|тыщ[аиу]?|миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|кк?|k|т|м"
CURRENCY = r"руб(?:лей|ля|ль)?|р|доллар(?:ов|а)?|евро"
UNIT = rf"т\.\s*р\b\.?|(?:{SCALE})(?:\.?\s*(?:{CURRENCY})\b|\s*₽|\b)|(?:{CURRENCY})\b|₽|\$|€"
COMPOUND = rf"(?:{NUMBER} *(?:миллиона?|млн|мил|м)|\bмиллион)\.? *\d{{1,3}}(?!\d)"
PRICE = re.compile(
    rf"(?:{COMPOUND}|\bтысяч +{NUMBER}|{NUMBER}|\b(?:{WORDS})\b(?: +(?:{WORDS})\b)*)"
    rf"(?:[ \xa0\u202f]*(?P<unit>{UNIT}))?",
    re.IGNORECASE,
)
MASK = re.compile(r"<[^>]*>|\\u[\da-fA-F]{4}")


def candidates(messages):
    for j, message in enumerate(messages):
        if message["side"]:
            continue
        original = message["text"]
        clean = MASK.sub(lambda m: " " * len(m[0]), original)
        for match in PRICE.finditer(clean):
            yield j, match, original[match.start() : match.end()]


def amount(price):
    s = price.lower().replace(" ", "").replace("\xa0", "").replace(",", ".")
    m = re.match(r"(\d+(?:\.\d+)*)(.*)", s)
    if not m:
        return 0
    number, unit = m.groups()
    if number.count(".") > 1 or re.fullmatch(r"\d+\.\d{3}", number):
        number = number.replace(".", "")
    scale = 1
    if unit.startswith(("млн", "мил", "лям")):
        scale = 1e6
    elif unit.startswith(("т", "к", "k")):
        scale = 1e3
    return min(float(number) * scale, 1e12)
