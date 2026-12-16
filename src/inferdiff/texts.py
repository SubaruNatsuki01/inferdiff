"""Built-in test texts, written for inferdiff (no third-party text). Mixed on purpose: prose in two
languages, code, math, structured data and a chat turn exercise different parts of a model."""

TEXTS: list[str] = [
    (
        "The night train left the coast a little after ten. Most of the passengers were asleep before the "
        "first tunnel, but an old man in the third car kept a notebook open on his knees and wrote down the "
        "name of every station, even the ones where the train did not stop. When the conductor asked him why, "
        "he said that he had made the same journey forty years earlier and wanted to know which places were "
        "still there and which had quietly disappeared from the line."
    ),
    (
        "Am Rand des Dorfes steht eine Bäckerei, die seit drei Generationen von derselben Familie geführt wird. "
        "Jeden Morgen um vier Uhr wird der Ofen angeheizt, und noch bevor die ersten Pendler zum Bahnhof gehen, "
        "duftet die ganze Straße nach frischem Brot. Die Großmutter besteht darauf, dass der Sauerteig nie "
        "ausgeht; sie füttert ihn seit über fünfzig Jahren und behauptet, er habe inzwischen seinen eigenen Kopf."
    ),
    (
        "def merge_intervals(intervals):\n"
        "    \"\"\"Merge overlapping [start, end] intervals and return them sorted.\"\"\"\n"
        "    result = []\n"
        "    for start, end in sorted(intervals):\n"
        "        if result and start <= result[-1][1]:\n"
        "            result[-1][1] = max(result[-1][1], end)\n"
        "        else:\n"
        "            result.append([start, end])\n"
        "    return result\n\n\n"
        "if __name__ == \"__main__\":\n"
        "    print(merge_intervals([[1, 3], [2, 6], [8, 10], [9, 12]]))\n"
    ),
    (
        "Problem: A tank holds 1200 litres. Pipe A fills it in 6 hours and pipe B empties it in 10 hours. "
        "If both pipes are open, how long does it take to fill the empty tank? Solution: Pipe A adds 1200/6 = "
        "200 litres per hour, pipe B removes 1200/10 = 120 litres per hour, so the net rate is 80 litres per "
        "hour. The tank is full after 1200/80 = 15 hours. Check: in 15 hours A adds 3000 litres and B removes "
        "1800 litres, which leaves exactly 1200 litres."
    ),
    (
        '{"order_id": 48213, "customer": {"name": "Example Customer", "city": "Springfield"}, '
        '"items": [{"sku": "BK-102", "title": "Field guide to clouds", "qty": 1, "price": 18.5}, '
        '{"sku": "MG-007", "title": "Enamel mug", "qty": 2, "price": 9.0}], "shipping": "standard", '
        '"total": 36.5, "notes": "Leave the parcel with the neighbour if nobody answers the door."}'
    ),
    (
        "User: I want to start running, but I get out of breath after two minutes. What should I do?\n"
        "Assistant: That is very common at the start. Alternate one minute of easy running with two minutes "
        "of walking, and repeat that eight times. Run slowly enough that you could still talk in short "
        "sentences. After a week, try two minutes of running and two of walking. Most people can run twenty "
        "minutes without a break within six to eight weeks if they train three times a week."
    ),
]
