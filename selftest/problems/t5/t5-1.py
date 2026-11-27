n = int(input()); a = list(map(int, input().split()))
print(sum(max(a[:i + 1]) for i in range(n)))
