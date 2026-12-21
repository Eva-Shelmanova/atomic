"""Объём текста ВКР без таблиц, рисунков, формул, кода, списка источников, содержания и приложений.

    python3 textvol.py ../src/vkr.md
Страница ≈ 1800 знаков с пробелами (TNR 14, интервал 1,5, поля 30/15/20/20 мм).
"""
import re
import sys

total, body, skip = 0, [], False
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.rstrip("\n")
    if re.match(r"#\*-? (Список использованных источников|Приложение|Содержание)", line, re.I):
        skip = True
    elif line.startswith("#*") or re.match(r"#{1,3} ", line):
        skip = False
    if skip or line.startswith(("@", "|", "//")) or not line.strip():
        continue
    body.append(line)
inside = False
chars = 0
for l in body:
    chars += len(re.sub(r"\[@[^\]]+\]", "[1]", l).replace("**", ""))
print(f"знаков с пробелами: {chars}; ≈ {chars / 1800:.1f} с. текста")
