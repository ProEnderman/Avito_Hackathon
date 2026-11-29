#include <bits/stdc++.h>

#define all(x) x.begin(), x.end()
// #define int long long
#define ar(x) array<int, x>

using namespace std;

struct ST {
  vector<pair<int, int>> st;

  ST(vector<int>& a) {
    int n = a.size();
    st.resize(4 * n);
    build(0, 0, n, a);
  }

  void build(int i, int l, int r, vector<int> &a) {
    if (l + 1 == r) {
      st[i] = {a[l], l};
      return;
    }
    int m = (l + r) / 2;
    build(i * 2 + 1, l, m, a);
    build(i * 2 + 2, m, r, a);
    st[i] = max(st[i * 2 + 1], st[i * 2 + 2]);
  }


  pair<int, int> get1(int i, int l, int r, int ql, int qr) {
    if (qr <= l || r <= ql) {
      return {-1, -1};
    }
    if (ql <= l && r <= qr) {
      return st[i];
    }
    int m = (l + r) / 2;
    return max(get1(i * 2 + 1, l, m, ql, qr), get1(i * 2 + 2, m, r, ql, qr));
  }
};

const int L = 17;
const int MAXN = 200500 * 18;
int go[MAXN][2];
int nextv = 1;

void add(int n) {
  int v = 0;
  for (int i = L; i >= 0; --i) {
    int c = (n >> i) & 1;
    if (!go[v][c]) {
      go[v][c] = nextv;
      ++nextv;
    }
    v = go[v][c];
  }
}

int mxxor(int n) {
  int v = 0;
  int res = 0;
  for (int i = L; i >= 0; --i) {
    res *= 2;
    int c = (n >> i) & 1;
    if (go[v][1 ^ c]) {
      ++res;
      v = go[v][1 ^ c];
    } else if (go[v][c]) {
      v = go[v][c];
    } else {
      return 0;
    }
  }
  return res;
}

int ans = 0;

void solve(int l, int r, vector<int> &a, ST &st) {
  if (l >= r) {
    return;
  }
  int indmx = st.get1(0, 0, a.size(), l, r).second;
  int mx = a[indmx];
  if (mx <= ans) {
    return;
  }

  for (int i = 0; i < nextv; ++i) {
    go[i][0] = go[i][1] = 0;
  }
  nextv = 1;

  int xoor = a[indmx];
  for (int i = indmx + 1; i < r; ++i) {
    xoor ^= a[i];
    add(xoor & mx);
    ans = max(ans, mx & xoor);
  }
  xoor = 0;
  for (int i = indmx - 1; i >= l; --i) {
    xoor ^= a[i];
    ans = max(ans, mx & (xoor ^ mx));
    ans = max(ans, mxxor(mx & xoor));
  }

  solve(l, indmx, a, st);
  solve(indmx + 1, r, a, st);
}

void sol() {
  ans = 0;
  int n;
  cin >> n;
  vector<int> a(n);
  for (int &el : a) {
    cin >> el;
  }
  ST st(a);
  solve(0, n, a, st);
  cout << ans << '\n';
}

signed main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  int t = 1;
  cin >> t;
  while (t--) {
    sol();
  }
}
