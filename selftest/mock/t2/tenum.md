Exhaustive search over small arrays.
```python
import random, itertools
def enumerate_small():
    out = []
    for n in range(1, 5):
        for a in itertools.product(range(1, 4), repeat=n):
            out.append(f"{n}\n" + " ".join(map(str, a)) + "\n")
    return out
def gen(rng, size):
    n = {"tiny": rng.randint(1, 4), "small": rng.randint(1, 10), "medium": rng.randint(1, 1000), "large": 1000}[size]
    return f"{n}\n" + " ".join(str(rng.randint(1, 5)) for _ in range(n)) + "\n"
```
