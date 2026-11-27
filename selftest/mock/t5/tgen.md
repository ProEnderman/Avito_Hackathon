```python
import random
def gen(rng, size):
    n = {"tiny": rng.randint(1, 4), "small": rng.randint(1, 10), "medium": rng.randint(1, 1000), "large": 200000}[size]
    return f"{n}\n" + " ".join(map(str, rng.sample(range(1, 10**9), n))) + "\n"
```
