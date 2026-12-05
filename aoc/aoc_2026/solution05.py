# `.· +·  `  · *·. +  ·`·    .  · ` ·• ·`  .  ` *·  *· `. ·    ·`*.  ·`.+··•. `·
# ·`. ·+ · .  *.  *·   ·   `*··+ Rhythmic Factory   ·  · *   ·.` ·     ·.* ·· .`
# +.·  `·   ·. ` *· +  https://adventofcode.com/2026/day/5   ··. `·*  ·  ` .+··*
# ··`· .• ··`   * . ·`     ·` +   ·· `   ·.*`·  .  · ·    `+·    . ··   ·. · *`.

import re
from typing import Callable

type Button = Callable[[int], int]


def parse(s: str) -> list[str]:
    return re.findall(r"\[(.*?)\]", s)


def oct(x: int, /) -> int:
    """Computes the octal representation of a number"""
    digits_rev = ""
    fac = 8
    while x:
        x, remainder = divmod(x, fac)
        digits_rev += str(remainder)

    res = int(digits_rev[::-1]) if digits_rev else 0
    return res


def bksp(x: int, /) -> int:
    return x // 10


def append(x: int, other: int) -> int:
    return int(str(x)+str(other))


def _replace(x: int, old: str, new: str) -> int:
    return int(str(x).replace(old, new))


def interpret_button(label: str) -> Button:
    """Takes the string label for a fancy microwave button and returns the corresponding function"""
    if label == "oct":
        return oct
    elif label == "bksp":
        return bksp
    elif label.isdigit():
        return lambda x: append(x, int(label))
    elif label.startswith("*"):
        return lambda x: x*int(label[1:])
    elif label.startswith("/"):
        return lambda x: x // int(label[1:])
    elif "->" in label:
        return lambda x: _replace(x, *label.split("->"))
    else:
        raise ValueError(f"Unrecognized button: {label!r}")


class FancyMicrowave:
    """A *fancy* microwave with complicated buttons."""

    MAX_DIGITS = 4

    def __init__(self, buttons: list[str]) -> None:
        """Initialize a microwave.
        buttons: list of button labels for the microwave"""
        self.funcs = tuple(interpret_button(button) for button in buttons)
        self._upper_limit = 10**self.MAX_DIGITS

    def step(self, value: int) -> set[int]:
        """Iterates over the values that can be reached with a single key press from the input value.
        This handles capping values to stay below the upper limit"""
        results = (f(value) for f in self.funcs)
        capped = (res if res < self._upper_limit else value for res in results)
        return set(capped)

    def bfs(self, start_value: int=0, n_presses: int|None=None) -> set[int]:
        """Runs breadth-first search from the starting values, returning the set of values that can be reached with
        up to n key presses. Terminates when n is exceeded, or no new values can be reached"""

        seen = {start_value}
        front = {start_value}  # Start by iterating from only the starting value
        stopat = float("inf") if n_presses is None else n_presses
        nits = 0
        while nits < stopat and front:
            nits += 1
            # Continue with the newly encountered, previously unseen values
            new = set.union(*(self.step(val) for val in front))
            front = new - seen
            seen |= new

        return seen


def solve(data: str) -> tuple[int|str, ...]:
    buttons = parse(data)
    m = FancyMicrowave(buttons)

    star1 = sum(m.bfs(n_presses=3))
    print(f"Solution to part 1: {star1}")

    star2 = sum(m.bfs())
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2026, 5
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
