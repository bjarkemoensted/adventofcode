# • ·.`· *· `•    ··•.  . · .`·*  .··*`·   ` . ·*  `·+ ·*.· ·*`. ·  . `· ·.· +·`
# `·.     .`*·*  .  ···.  * ·   · Perilous Pier .·+·.`  · ..`·  *`•.  · ·  *.·` 
# ·•`·  · ·   · .  *`  https://adventofcode.com/2026/day/4 ·  . ·  ·  .+·`·.`*.·
#  .· ·.*·`   · +·.`    ·+.·  ·. *` · +`·   •·. ·.   ·       .·*· ` ·  `+.  ·.· 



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


def repeats(s: str, n_chars: int) -> bool:
    """Checks whether the input string can be interpreted as some pattern
    of n characters, repeated. Works by comparing a pattern of n characters agains every
    n'th character in the string. Every such character must be the same, or the 'missing' delimiter."""

    # Start with every character in the pattern as None - not yet 'locked'
    locked: list[str|None] = [None for _ in range(n_chars)]
    for i, char in enumerate(s):
        # Wildcards can match anything, so ignore those
        if char == MISSING:
            continue
        ind = i % len(locked)
        # Lock to this character if still free, otherwise, check match
        if locked[ind] is None:
            locked[ind] = char
        elif locked[ind] != char:
            return False
        #
    return True


def min_instructions(s: str) -> int:
    """Determines the minimum number of instructions to express the string"""
    return next(i for i in range(1, len(s)+1) if repeats(s, i))


def solve(data: str) -> tuple[int|str, ...]:
    barcodes = parse(data)

    star1 = sum(map(min_instructions, barcodes))
    print(f"Solution to part 1: {star1}")

    star2 = min_instructions("".join(barcodes))
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2026, 4
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
