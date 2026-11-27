#include <cstdio>
#include <algorithm>
int main() {
    int n; scanf("%d", &n);
    int best = -2000000000, cur = 0;
    for (int i = 0; i < n; i++) {
        int x; scanf("%d", &x);
        cur = std::max(cur + x, x);
        best = std::max(best, cur);
    }
    printf("%d\n", best);
}
