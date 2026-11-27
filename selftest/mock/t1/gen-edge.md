```python
import random
def gen(rng, size):
    n = rng.randint(1, 5)
    return f"{n}\n" + " ".join(str(rng.choice([-10**9, 10**9, 0, 1, -1])) for _ in range(n)) + "\n"
```
