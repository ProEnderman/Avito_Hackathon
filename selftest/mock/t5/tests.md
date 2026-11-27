Hypothesis: max(a[:i+1]) makes it quadratic.
```python
def tests():
    n = 200000
    return [f"{n}\n" + " ".join(map(str, range(1, n + 1))) + "\n"]
```
