# .`*  ·. `·* .    `·  • ·    `*.·`   ·   *.` ··  `+.· `  *     ·+ ·*`. ` ·. •`·
# ·*.``    .· +· * .`  · *·`   ·•` Foggy Forest  `•··*.·.   `   ` ·.·      *`·.`
#  ` +· ·. *` `  ·     https://adventofcode.com/2026/day/3  · · . `  *·+·`  .··`
# .·`·  +   .··``   .·`  .•· `· `* ·  • · ` .· ` *  ·.   ·.·   ` · ` · `*· `·.  

from typing import Iterator

import numpy as np
import numpy.typing as npt

TREE = "#"
GROUND = "."

type Coord = tuple[int, int]


def parse(s: str) -> npt.NDArray[np.str_]:
    res = np.array([list(line) for line in s.splitlines()])
    return res


class Forest:
    """Represents the forest, with handy methods for iterating over trees and counting squares"""

    def __init__(self, map_: npt.NDArray[np.str_]) -> None:
        self.M = map_.copy()
        self.rows, self.cols = self.M.shape
        self.tree_coords: list[Coord] = [(i.item(), j.item()) for i, j in zip(*np.where(self.M == TREE))]
        # Store set of tree coordinates, for quick lookup
        self._trees_set = set(self.tree_coords)

    def _get_trees_east(self, i0: int, j0: int) -> Iterator[Coord]:
        """Given the input coordinates (i0, j0), generate coordinates to the east (i0, j>j0) with trees"""
        yield from ((i0, j) for j in np.where(self.M[i0, :] == TREE)[0] if j > j0)

    def _get_trees_southeast(self, i0: int, j0: int) -> Iterator[Coord]:
        """Get all coordinates to the southeast containing trees. Has to be strictly east (delta j > 0)"""
        yield from ((i_, j_) for i_, j_ in self.tree_coords if i_ >= i0 and j_ > j0 and (i_, j_) != (i0, j0))

    def count_squares(self, include_rotated: bool=False) -> int:
        """Counts the number of tree squares in the forest. if include_rotated, also checks for rotated squares"""

        # How to generate candidates for eastern/north-eastern square corners from a given tree
        corner_iter = self._get_trees_southeast if include_rotated else self._get_trees_east

        res = 0

        # Check each tree for squares
        for north in self.tree_coords:
            i0, j0 = north

            # Grab candidates for eastern/northeastern corners
            eastern_corners = corner_iter(i0, j0)
            for east in eastern_corners:
                # Compute coordinates of remaining corners if there is a square here
                ie, je = east
                di = ie - i0
                dj = je - j0
                assert di >= 0 and dj >= 0
                west = (i0 + dj, j0 - di)
                south = (i0 + di + dj, j0 - di + dj)
                # There's is a square if all 4 corners are in the set of coordinates with trees
                corners = [north, east, west, south]
                assert len(set(corners)) == 4
                res += all(corner in self._trees_set for corner in corners)

        return res


def solve(data: str) -> tuple[int|str, ...]:
    map_ = parse(data)
    forest = Forest(map_)

    star1 = forest.count_squares()
    print(f"Solution to part 1: {star1}")

    star2 = forest.count_squares(include_rotated=True)
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2026, 3
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
