```python
import random, itertools
def gen(rng, size):
    n = {"tiny": rng.randint(0, 4), "small": rng.randint(1, 10), "medium": rng.randint(1, 1000), "large": 200000}[size]
    lim = {"tiny": 3, "small": 10, "medium": 10**9, "large": 10**9}[size]
    return f"{n}\n" + " ".join(str(rng.randint(-lim, lim)) for _ in range(n)) + "\n"
def enumerate_small():
    out = []
    for n in (1, 2, 3):
        for a in itertools.product(range(-2, 3), repeat=n):
            out.append(f"{n}\n" + " ".join(map(str, a)) + "\n")
    return out
```
