# .·  · *• · .·  ` *·.` +      +  ·    ·`. * ·   *.·  ` · .•·   *.·   ` + . `  ·
# *·`·   . *··  ` ·   *· `   ·+·* Not Quite Lisp  ` ·      . *` ·  `·*    *`.·· 
# · .* `·    ` *. ·    https://adventofcode.com/2015/day/1 ·` ·`  * .· ` • ··.`*
#  .•` ·`·   * ·  .` +  ·  *·.   ·`  ·+·*  .•·` ·  `*·    ·`*.  `• ·*    ·  *·.`


DEPTH_MAP = d = {"(": 1, ")": -1}


def sum_depths(s: str) -> int:
    return sum(DEPTH_MAP[char] for char in s)


def get_deindent_location(s: str) -> int:
    running = 0
    for i, char in enumerate(s):
        running += d[char]
        if running < 0:
            return i + 1
        #
    
    raise RuntimeError("No deindent found")


def solve(data: str) -> tuple[int|str, int|str]:
    s = data

    star1 = sum_depths(s)
    print(f"Solution to part 1: {star1}")

    star2 = get_deindent_location(s)
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2015, 1
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
