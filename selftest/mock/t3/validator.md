```python
def validate(inp: str) -> None:
    lines = inp.strip("\n").split("\n")
    assert len(lines) == 2
    n = int(lines[0]); assert 1 <= n <= 1000
    a = lines[1].split(); assert len(a) == n
    assert all(1 <= int(x) <= 100 for x in a)
```
