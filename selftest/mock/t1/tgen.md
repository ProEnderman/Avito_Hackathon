```python
import random
def gen(rng, size):
    n = rng.randint(1, 3)
    return f"{n}\n" + " ".join(str(rng.randint(-5, -1)) for _ in range(n)) + "\n"
```
