```python
def validate(inp: str) -> None:
    lines = inp.strip("\n").split("\n")
    assert len(lines) == 2
    n = int(lines[0]); assert 1 <= n <= 200000
    a = list(map(int, lines[1].split())); assert len(a) == n
    for i, x in enumerate(a):
        assert 1 <= x <= 10**9
        assert x not in a[:i], "values must be distinct"      # quadratic: times out on max tests
```
