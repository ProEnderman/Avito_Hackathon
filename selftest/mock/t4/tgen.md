```python
import random
def gen(rng, size):
    hi = {"tiny": 3, "small": 10, "medium": 1000, "large": 1000}[size]
    return f"{rng.randint(1, hi)} {rng.randint(1, hi)}\n"
```
