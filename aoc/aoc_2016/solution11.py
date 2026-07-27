# ·*.+`·   ·*  •`   ·   ·  +. · *   ·`·`•.  ··      `* · ` ·.    ·+    ` ·   .·+
#  ·`·+ `.  · *  .    Radioisotope Thermoelectric Generators  .    ·    ·*`·`+. 
# `·  .  ·  ` ·.·    ` https://adventofcode.com/2016/day/11   ·`    .·• + .`·· ·
# ·`· ·+. ·`   · · * ·•` · . `*·  . `  ·  `   •·.`·   ·`+ .  ·*  +·   · `.·* `·`

import re
from copy import deepcopy
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations
from typing import Iterator, Literal

import numpy as np
from numpy.typing import NDArray

type dicttype = dict[int, dict[str, tuple[str, ...]]]
type category = Literal["generators", "microchips"]
FIRST_FLOOR = 1
N_MOVE_MAX = 2


class PriorityQueue[T]:
    """Priority queue, with internal tie-breaker to avoid comparison
    between queued objects on tied priorities"""

    def __init__(self, *args: T, initial_priority=0) -> None:
        self._counter = 0
        self._a: list[tuple[int, int, T]] = []
        for val in args:
            self.push(val=val, priority=initial_priority)
        #

    def pop(self) -> tuple[int, T]:
        priority, _, val = heappop(self._a)
        return priority, val

    def push(self, val: T, priority: int) -> None:
        elem = (priority, self._counter, val)
        self._counter += 1
        heappush(self._a, elem)
    
    def __len__(self) -> int:
        return len(self._a)
    
    def __bool__(self) -> bool:
        return bool(self._a)
    #


@dataclass
class State:
    locations: NDArray[np.int_]
    elevator: int=FIRST_FLOOR

    def __post_init__(self) -> None:
        if self.elevator < FIRST_FLOOR:
            raise ValueError
        #
    
    def __hash__(self) -> int:
        arr = self.locations
        arr_hash = (arr.shape, arr.dtype, arr.tobytes())
        tup = (self.elevator, arr_hash)
        return hash(tup)

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, self.__class__):
            return NotImplemented
        
        return self.elevator == value.elevator and np.all(self.locations == value.locations).item()


def parse(s: str) -> dicttype:
    d: dicttype = dict()
    floor = FIRST_FLOOR
    for line in s.split("\n"):
        generators = tuple(re.findall(r"\ba (\S*) generator", line))
        microchips = tuple(re.findall(r"\ba (\S*)-compatible microchip", line))
        floor_data = dict(generators=generators, microchips=microchips)
        d[floor] = floor_data

        floor += 1
    
    return d


class Graph:
    def __init__(self, data: dicttype, canonical_form: bool=True) -> None:
        """data: Data for the initial state.
        canonical_form: whether to exploit the fact that states are equivalent when permuting the
        material types. If True, will reorder materials based on the location of generator + microchip."""

        self.canonical_form = canonical_form
        # Determine floors and materials in the data
        self.max_floor = max(data.keys())
        self.floors = tuple(range(FIRST_FLOOR, self.max_floor+1))
        self.item_types: tuple[category, ...] = ("generators", "microchips")
        self.gind, self.mind = range(len(self.item_types))

        a, b = (sorted(sum([list(v[m]) for v in data.values()], [])) for m in self.item_types)
        assert a == b
        self.materials = tuple(a)
        self.mat2ind = {m: i for i, m in enumerate(self.materials)}
        self.data_shape = (len(self.item_types), len(self.materials))
        
        self.initial_state = self._state_from_data(data)  # !!!

    def _state_from_data(self, data: dicttype) -> State:
        """Initialize a state from dictionary data"""
        m = np.full(shape=self.data_shape, fill_value=-1, dtype=int)
        for floor, contents in data.items():
            for i, type_ in enumerate(self.item_types):
                for material in contents[type_]:
                    j = self.mat2ind[material]
                    m[i, j] = floor
                #
            #
        
        res = State(elevator=FIRST_FLOOR, locations=m)
        return res

    def _display_single(self, state: State) -> None:
        """Renders as state as ascii, similar to the online example"""

        lines = [["." for _ in range(2*len(self.materials) + 2)] for _ in self.floors]
        for i, floor in enumerate(self.floors):
            lines[i][0] = f"F{floor}"
        
        labels = (s[0].upper() for s in self.item_types)
        mappings = tuple(zip(labels, state.locations))

        floormap = {floor: i for i, floor in enumerate(self.floors)}
        lines[floormap[state.elevator]][1] = "E"
        offset = 2
        for i, m in enumerate(self.materials):
            for shift, (type_, floors) in enumerate(mappings):
                ind = offset + i*len(mappings) + shift
                floor = floors[self.mat2ind[m]]
                lines[floormap[floor]][ind] = f"{self.materials[i][0].upper()}{type_}"
            #

        len_ = max(len(str_) for line in lines for str_ in line)
        lines = [[str_+(len_ - len(str_))*" " for str_ in line] for line in lines]
        s = "\n".join(["  ".join(line) for line in reversed(lines)])
        print(s, end="\n\n")

    def display(self, *states: State) -> None:
        for i, state in enumerate(states):
            self._display_single(state)
            if i != len(states) - 1:
                print()
            #
        #

    def state_is_fried(self, state: State) -> bool:
        """Checks whether any microchips get fried in the input state"""

        irradiated_floors = set(state.locations[self.gind])

        for gfloor, mfloor in state.locations.T:
            shielded = gfloor == mfloor
            if mfloor in irradiated_floors and not shielded:
                return True
            #

        return False

    def _make_state_canonical(self, state: State) -> State:
        """Returns the canonical representation of a state, with materials ordered by
        the current floors where the items of that material are located."""
        idx = np.lexsort(state.locations)
        permuted = state.locations[:, idx].copy()
        res = State(elevator=state.elevator, locations=permuted)
        return res

    def get_neighbors(self, state: State) -> Iterator[State]:
        """Generates all adjacent states reachable by moving the elevator up or down one floor,
        and transporting any possible combination of cargo with it"""
        
        # Try moving the elevator up and down
        for delta in (+1, -1):
            target_floor = state.elevator + delta
            floor_is_valid = FIRST_FLOOR <= target_floor <= self.max_floor
            if not floor_is_valid:
                continue
            
            # Get the indices of the items on current floor
            inds = [(i, j) for i, j in np.argwhere(state.locations == state.elevator)]
            
            # Generator of all combinations of items on the floor
            transport_inds = (comb for n in range(1, N_MOVE_MAX + 1) for comb in combinations(inds, n))
            for comb in transport_inds:
                m = state.locations.copy()
                # Create state after moving elevator + cargo
                for i, j in comb:
                    m[i, j] = target_floor
                
                if self.canonical_form:
                    idx = np.lexsort(m)
                    m[:] = m[:, idx]
                
                new_state = State(
                    elevator=target_floor,
                    locations=m
                )

                yield new_state
            #
        #
    
    def bfs(self, maxiter: int=-1) -> int:
        """Determines an optimal solution to the elevator problem using breadth-first search.
        maxiter: optional limit to the number of algorithm iterations."""

        s0 = self.initial_state
        d_g: dict[State, int] = {s0: 0}

        camefrom: dict[State, State] = dict()
        queue = PriorityQueue(s0, initial_priority=0)
        nits = 0

        while queue:
            nits += 1
            if nits > maxiter and maxiter != -1:
                break

            dist, u = queue.pop()
            if u in d_g and d_g[u] != dist:
                continue

            for v in self.get_neighbors(u):
                if self.state_is_fried(v):
                    continue

                g_tentative = d_g[u] + 1
                # Since we're only incrementing one time step at a time, it's safe to return immediately
                if np.all(v.locations == self.max_floor):
                    return g_tentative

                improved = g_tentative < d_g.get(v, float("inf"))
                if improved:
                    d_g[v] = g_tentative
                    camefrom[v] = u
                    queue.push(v, priority=g_tentative)
                #
            #

        raise RuntimeError("No solution found")
    #


def add_extra_items(data: dicttype) -> dicttype:
    """Adds the additional material of chips and generators for part 2"""
    res = deepcopy(data)
    more_stuff = ("elerium", "dilithium")
    for k in ("generators", "microchips"):
        res[1][k] += more_stuff
    
    return res


def solve(data: str) -> tuple[int|str, int|str]:
    d = parse(data)
    G = Graph(d)

    star1 = G.bfs()
    print(f"Solution to part 1: {star1}")

    d = add_extra_items(d)
    G2 = Graph(d)
    star2 = G2.bfs()
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2016, 11
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
