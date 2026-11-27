```python
def validate(inp: str) -> None:
    t = inp.split()
    n = int(t[0]); assert 1 <= n <= 1000
    assert len(t) == n + 1
    assert all(1 <= int(x) <= 100 for x in t[1:])
```
