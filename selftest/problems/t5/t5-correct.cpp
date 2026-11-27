#include <bits/stdc++.h>
int main(){ int n; scanf("%d",&n); long long s=0, m=0; for(int i=0;i<n;i++){ long long x; scanf("%lld",&x); m=std::max(m,x); s+=m; } printf("%lld\n",s); }
