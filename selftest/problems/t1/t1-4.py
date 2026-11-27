n = int(input())
a = list(map(int, input().split()))
best = max(a[0], a[1]) if n > 1 else a[1]
cur = 0
for x in a:
    cur = max(cur + x, x)
    best = max(best, cur)
print(best)
