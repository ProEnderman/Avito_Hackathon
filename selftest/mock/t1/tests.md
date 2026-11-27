Hypotheses: overflow of int, quadratic loop.
```python
def tests():
    n = 200000
    res = []
    # overflow + TLE: all maximal values
    res.append(f"{n}\n" + " ".join(["1000000000"] * n) + "\n")
    return res
```
