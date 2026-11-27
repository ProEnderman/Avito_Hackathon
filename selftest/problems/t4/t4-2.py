import sys
a, b = map(int, input().split())
while a == b:
    sys.stdout.write(("%d\n" % a) * 100000)
print(a + b)
