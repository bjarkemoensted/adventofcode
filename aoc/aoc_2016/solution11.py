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

raw = """The first floor contains a hydrogen-compatible microchip and a lithium-compatible microchip.
The second floor contains a hydrogen generator.
The third floor contains a lithium generator.
The fourth floor contains nothing relevant."""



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


@dataclass(frozen=True)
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

    def state_is_target(self, state: State) -> bool:
        """Checks whether we've moved everything to the top floor"""
        res = np.all(state.locations == self.max_floor).item()
        return res

    def heuristic(self, state: State) -> int:
        return 0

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
                new_state = State(
                    elevator=target_floor,
                    locations=m
                )
                if self.canonical_form:
                    new_state = self._make_state_canonical(new_state)

                yield new_state
            #
        #
    
    def solve(self, maxiter: int=-1) -> list[State]:
        d_g: dict[State, int] = {self.initial_state: 0}

        s0 = self.initial_state
        f0 = self.heuristic(s0)

        camefrom: dict[State, State] = dict()
        queue = PriorityQueue(s0, initial_priority=f0)
        record = float("inf")
        nits = 0

        while queue:
            nits += 1
            if nits > maxiter and maxiter != -1:
                break

            if nits % 1000 == 0:
                print(f"{nits=}, {record=}, queue length: {len(queue)}")
            
            _, u = queue.pop()

            if self.state_is_target(u):
                print("EYY!!!!", nits)
                path = [u]
                while path[-1] in camefrom:
                    path.append(camefrom[path[-1]])
                path.reverse()
                return path
            
            for v in self.get_neighbors(u):
                if self.state_is_fried(v):
                    continue

                g_tentative = d_g[u] + 1

                record = min(record, g_tentative)

                assert isinstance(v, State)
                improved = g_tentative < d_g.get(v, float("inf"))
                if improved:
                    d_g[v] = g_tentative
                    camefrom[v] = u
                    f_score = g_tentative + self.heuristic(v)
                    queue.push(v, priority=f_score)
                #
            #

        raise RuntimeError("No solution found")


def add_extra_items(data: dicttype) -> dicttype:
    res = deepcopy(data)
    more_stuff = ("elerium", "dilithium")
    for k in ("generators", "microchips"):
        res[1][k] += more_stuff
    
    return res


def solve(data: str) -> tuple[int|str, int|str]:
    d = parse(data)
    G = Graph(d)

    path = G.solve()
    star1 = len(path) - 1

    # print(3*"\n**************")
    
    # G.display(*path)

    print(f"Solution to part 1: {star1}")

    d = add_extra_items(d)
    G2 = Graph(d)

    G2.display(G2.initial_state)


    path2 = G2.solve()

    star2 = len(path2) - 1
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2016, 11
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
