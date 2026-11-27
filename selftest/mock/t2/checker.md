```python
def check(inp, expected, got):
    t = inp.split(); n = int(t[0]); a = list(map(int, t[1:]))
    g = got.split()
    if len(g) != 1 or not g[0].lstrip("-").isdigit():
        return False
    i = int(g[0])
    return 1 <= i <= n and a[i - 1] == max(a)
```
