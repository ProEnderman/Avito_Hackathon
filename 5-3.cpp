#include<bits/stdc++.h>
using namespace std;

#define int long long

const int N=2e5+5;

struct trie{
	struct node{int ch[2],cnt;};
	vector<node> tree;
	vector<int> rt;
	inline int insert(int rtt,int val) {
		int cur=tree.size();
		tree.push_back(tree[rtt]);
		tree[cur].cnt++;
		int p=cur;
		for(int i=17;i>=0;i--) {
			int b=(val>>i)&1,sz=tree.size();
			tree.push_back(tree[tree[p].ch[b]]);
			tree[sz].cnt++;
			tree[p].ch[b]=sz;
			p=sz;
		}
		return cur;
	}inline void query(int l,int r,int bit,int x,int msk,int cur,int &maxn) {
		int temp=msk&((1<<(bit+1))-1);
		if(cur+temp<=maxn) return;
		if(bit<0) {maxn=max(maxn,cur);return;}
		if(!((msk>>bit)&1)) {
			for(int b:{0,1}) {
				int cnt=tree[tree[r].ch[b]].cnt-tree[tree[l].ch[b]].cnt;
				if(cnt) query(tree[l].ch[b],tree[r].ch[b],bit-1,x,msk,cur,maxn);
			}
		}else {
			int to=((x>>bit)&1)^1;
			int cnt=tree[tree[r].ch[to]].cnt-tree[tree[l].ch[to]].cnt;
			if(cnt) query(tree[l].ch[to],tree[r].ch[to],bit-1,x,msk,cur|(1<<bit),maxn);
			cnt=tree[tree[r].ch[to^1]].cnt-tree[tree[l].ch[to^1]].cnt;
			if(cnt) query(tree[l].ch[to^1],tree[r].ch[to^1],bit-1,x,msk,cur,maxn);
		}
	}
}t1;

int t,n;
stack<int> s;
int l[N],r[N],pre[N],a[N];

signed main() {
	cin>>t;
	while(t--) {
		cin>>n;while(!s.empty()) s.pop();
		for(int i=1;i<=n;i++) {
			cin>>a[i];
			pre[i]=pre[i-1]^a[i];
		}int ans=0;
		for(int i=1;i<n;i++) ans=max(ans,(a[i]^a[i+1])&max(a[i],a[i+1]));
		t1.tree.clear();
		t1.tree.push_back({{0,0},0});
		t1.rt.assign(n+2,0);
		for(int i=1;i<=n;i++) {
			while(!s.empty()&&a[s.top()]<=a[i]) s.pop();
			l[i]=s.empty()?0:s.top();
			s.push(i);
		}while(!s.empty()) s.pop();
		for(int i=n;i>=1;i--) {
			while(!s.empty()&&a[s.top()]<a[i]) s.pop();
			r[i]=s.empty()?n+1:s.top();
			s.push(i);
		}t1.rt[0]=t1.insert(0,pre[0]);
		for(int i=1;i<=n;i++) t1.rt[i]=t1.insert(t1.rt[i-1],pre[i]);
		for(int k=1;k<=n;k++){
			if(a[k]<=ans) continue;
			int lenl=k-l[k];
			int lenr=r[k]-k;
			if(lenl<=lenr) {
				for(int i=l[k];i<k;i++) {
					int ql=k,qr=r[k]-1;
					if(i==k-1) ql=k+1;
					if(ql<=qr) {
						int lrt=(ql==0)?0:t1.rt[ql-1];
						int rrt=t1.rt[qr];
						t1.query(lrt,rrt,17,pre[i],a[k],0,ans);
					}
				}
			}else {
				for(int i=k;i<r[k];i++) {
					int ql=l[k],qr=k-1;
					if(i==k) qr=k-2;
					if(ql<=qr) {
						int lrt=(ql==0)?0:t1.rt[ql-1];
						int rrt=t1.rt[qr];
						t1.query(lrt,rrt,17,pre[i],a[k],0,ans);
					}
				}
			}
		}cout<<ans<<'\n';
	}
	return 0;
}
