```python
import random
def gen(rng, size):
    n = {"tiny": rng.randint(1, 4), "small": rng.randint(1, 10), "medium": rng.randint(1, 1000), "large": 1000}[size]
    return f"{n}\n" + " ".join(str(rng.randint(1, 5)) for _ in range(n)) + "\n"
```
