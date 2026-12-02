# `.·· ·* . `  · `·     ·* ` *· ·* .`  ·  ·   · .* ·`·+    *  ·.  `+·`  *  ··.*`
# ·`.+·*`  ··   `·     ·*  · · Fulminating Farmland    `+·   • · ·+`* ·. `·` •·*
# *  ·.` *·   ·    .·· https://adventofcode.com/2026/day/2  ·  ` .   ·*·.+`  ·*`
# `·*.·+ · * `• ·   *`·  · • .`·*`·    ·  *·  `+`·  ·.  * `·•· *·`.  `· •· * ` ·

from collections import Counter, defaultdict
from itertools import pairwise, product

type Instruction = list[str]
PATTERN = tuple("roygbv")
STARTAT = "r"

# Compute all pairwise dists
inds = {char: i for i, char in enumerate(PATTERN)}
DISTS: dict[str, dict[str, int]] = defaultdict(dict)
for a, b in product(PATTERN, repeat=2):
    dist = (inds[b]-inds[a]) % len(inds)
    DISTS[a][b] = dist if dist != 0 else len(PATTERN)


def parse(s: str) -> Instruction:
    return list(s)


def compute_distance(instructions: Instruction, startat: str=STARTAT) -> int:
    """Computes the distance travelled for a given sequence of waypoints"""
    res = sum(DISTS[a][b] for a, b in pairwise([startat]+instructions))
    return res


def reorder(instructions: Instruction, startat: str=STARTAT) -> Instruction:
    """Reorders the input instructions to greedily maximize distance traversed (farthest waypoint from current
    is always selected)"""
    
    res: list[str] = []
    c: dict[str, int] = Counter(instructions)
    current = startat
    while c:
        # Figure out where to go from here
        target = max(c.keys(), key=lambda t: DISTS[current][t[0]], default=current)
        if target == current:
            # Repeat n times if we're going from x to x
            res += [current]*c.pop(current)
        else:
            # Otherwise just consume 1 of the new waypoint and update current
            res += [target]
            c[target] -= 1
            current = target

    return res


def solve(data: str) -> tuple[int|str, ...]:
    instructions = parse(data)

    star1 = compute_distance(instructions)
    print(f"Solution to part 1: {star1}")

    reordered = reorder(instructions)
    star2 = compute_distance(reordered)
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2026, 2
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
