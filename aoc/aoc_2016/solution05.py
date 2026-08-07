# ·· + ` ·*.· +. ·  .    • ·    `  ·`.+· *  · ` ·   `* . · *·`.+  ·   ·  `·*. *·
# `  ·.·.•     +* ·.* ·* How About a Nice Game of Chess? +   ··  .`*   . ·  `· *
# .·  `*·+.` `  ·* · . https://adventofcode.com/2016/day/5 ·*     •+ ` ·    * `.
# *`· ·.` `·•*·`.  *·`. · *  ·`            `.* · `.    *· ·  + ·*`.·  * ·  `.*· 


import hashlib
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import cpu_count
from typing import Iterator

INTERESTING_PREFIX = "00000"
BATCH_SIZE = 50_000  # number of indices to consider in each batch
N_WORKERS = cpu_count()


def parse(s: str):
    res = s.strip()
    return res


def get_interesting_hashes(door_id: str, indices: list[int]) -> list[str]:
    """Takes a door ID and a list of indices.
    Returns the MD5 hashes of the 'interesting' ones (where the hash starts with
    the interesting prefix)"""
    
    res: list[str] = []
    for index in indices:
        key = door_id+str(index)
        hash_ = hashlib.md5(key.encode())
        hex_ = hash_.hexdigest()
        if hex_.startswith("00000"):
            res.append(hex_)
        #
    return res


def iterate_interesting(door_id: str) -> Iterator[str]:
    """Iterator over the 'interesting' hashes for a given door"""
    queue: deque[Future] = deque()
    reached = 0
    
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        while True:
            while len(queue) < N_WORKERS:
                # Make next batch of indices
                indices = list(range(reached, reached + BATCH_SIZE))
                reached += BATCH_SIZE
                # Submit job for finding the interesting hashes
                job = pool.submit(get_interesting_hashes, door_id, indices)
                queue.append(job)
            
            # Yield any interesting hashes in this results batch
            job = queue.popleft()
            yield from job.result()
        #
    #


def crack_password(door_id: str, password_length: int=8, in_order: bool=True) -> str:
    """Cracks the password for the specified door.
    in_order specifies whether the characters are determined left to right,
    or using the more 'inspired' mechanism from part 2"""
    
    password_chars = ["-" for _ in range(password_length)]
    i = 0
    hashes = iterate_interesting(door_id)

    while any(c == "-" for c in password_chars):
        hash_ = next(hashes)
        if in_order:
            # If left-to-right, just insert the character at the next position
            password_chars[i] = hash_[5]
            i += 1
        else:
            # If unordered determine position to insert
            pos_str = hash_[5]
            if not pos_str.isdigit():
                continue
            pos = int(pos_str)
            if not (0 <= pos < password_length):
                continue
            
            val = hash_[6]
            if password_chars[pos] == "-":
                password_chars[pos] = val
            #

        print(f"Password: {''.join(password_chars)}, hashing with {i}", end="\r")
    
    print()
    return "".join(password_chars)


def solve(data: str) -> tuple[int|str, int|str]:
    door_id = parse(data)

    star1 = crack_password(door_id=door_id)
    print(f"Solution to part 1: {star1}")

    print()
    star2 = crack_password(door_id=door_id, in_order=False)
    print(f"Solution to part 2: {star2}")

    return star1, star2


def main() -> None:
    year, day = 2016, 5
    from aocd import get_data
    raw = get_data(year=year, day=day)
    solve(raw)


if __name__ == '__main__':
    main()
