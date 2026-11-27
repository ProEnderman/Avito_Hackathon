Here is the validator:
```python
def validate(inp: str) -> None:
    lines = inp.strip("\n").split("\n")
    assert len(lines) == 2, "expected 2 lines"
    n = int(lines[0])
    assert 1 <= n <= 200000, "n out of range"
    a = lines[1].split()
    assert len(a) == n, "wrong count"
    for t in a:
        assert -10**9 <= int(t) <= 10**9, "value out of range"
```
