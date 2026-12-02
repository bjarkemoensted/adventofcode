# `·.•·.·*.   +·.·.  *`  · *·+ · .·+   ·    *·.· · * ·      *.·· ` • ·. ·  ·`.+·
# .·+·     ·*`.   · * · · .   ·.·   Dusty Shed  · .  +. `  ·  + .*  ·.`*.·  *·.+
# ·*· .* · .·· . ` ·*. https://adventofcode.com/2026/day/1  · ` *  ·   · +.`·*`.
# ·.*  · .·• *· · +.·   `  · · *. + ·`·   ·•.· ·. * ·.· · * ` .*··  .`· + ·*   ·


from collections import Counter
from functools import reduce
from operator import mul


def parse(s: str) -> list[int]:
    return list(map(int, s.splitlines()))


def solve(data: str) -> tuple[int|str, ...]:
    numbers = parse(data)
    n_multiply = 3
    c = Counter(numbers)
    ordered = sorted(c.keys(), key=c.__getitem__, reverse=True)

    star1 = reduce(mul, ordered[:n_multiply], initial=1)
    print(f"Solution to part 1: {star1}")

    star2 = reduce(mul, ordered[-n_multiply:], initial=1)
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2026, 1
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
