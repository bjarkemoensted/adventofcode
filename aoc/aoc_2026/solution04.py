# • ·.`· *· `•    ··•.  . · .`·*  .··*`·   ` . ·*  `·+ ·*.· ·*`. ·  . `· ·.· +·`
# `·.     .`*·*  .  ···.  * ·   · Perilous Pier .·+·.`  · ..`·  *`•.  · ·  *.·` 
# ·•`·  · ·   · .  *`  https://adventofcode.com/2026/day/4 ·  . ·  ·  .+·`·.`*.·
#  .· ·.*·`   · +·.`    ·+.·  ·. *` · +`·   •·. ·.   ·       .·*· ` ·  `+.  ·.· 

from itertools import cycle, product


raw = """rro??
?g
?g???
??r?????
??g?
??
yy?v?o
???v
b?g??
?y??v?or
????r?o
??
?????
?r??v?r"""


COLORS = tuple("roygbv")
MISSING = "?"


def parse(s: str) -> list[str]:
    return s.splitlines()


def repeats(pattern: str, string: str) -> bool:
    """Checks whether the input string can be interpreted as
    repeating instances of the pattern"""
    if MISSING in pattern:
        raise ValueError
    return all(a == b or a == MISSING for a, b in zip(string, cycle(pattern), strict=False))


def expand(pattern: str) -> list[str]:
    """Expands all possible combinations of characters at the missing indices"""
    inds = [i for i, c in enumerate(pattern) if c == MISSING]
    if not inds:
        return [pattern]

    res: list[str] = []
    chars = list(pattern)
    for replacements in product(COLORS, repeat=len(inds)):
        comb = chars.copy()
        for i, val in zip(inds, replacements, strict=True):
            comb[i] = val
        res.append("".join(comb))
    return res



def min_instructions(s: str) -> int:
    """Determines the minimum number of instructions to express the string"""
    for i in range(1, len(s)):
        print(i)
        patterns = expand(s[:i])
        if any(repeats(pattern, s) for pattern in patterns):
            return i
    return len(s)


def solve(data: str) -> tuple[int|str, ...]:
    barcodes = parse(data)

    # TODO solve puzzle
    star1 = sum(map(min_instructions, barcodes))
    print(f"Solution to part 1: {star1}")

    star2 = None
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2026, 4
    from aocd import get_data
    #raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
