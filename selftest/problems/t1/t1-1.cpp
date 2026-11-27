#include <cstdio>
#include <algorithm>
int main() {
    int n; scanf("%d", &n);
    long long best = 0, cur = 0;
    for (int i = 0; i < n; i++) {
        long long x; scanf("%lld", &x);
        cur = std::max(cur + x, 0LL);
        best = std::max(best, cur);
    }
    printf("%lld\n", best);
}
