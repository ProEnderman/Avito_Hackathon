n = int(input()); a = list(map(int, input().split()))
b = a[:-1] if n > 1 else a
print(b.index(max(b)) + 1)
