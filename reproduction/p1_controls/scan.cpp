// Ranked tie-block scan for the fixed conditional bootstrap. C++11.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
int main(int argc,char**argv){
    if(argc!=4) return 1;
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    const int B=std::atoi(argv[1]),K=std::atoi(argv[2]),L=std::atoi(argv[3]);
    std::vector<uint16_t> counts(B*K),a(5*L);
    if(fread(counts.data(),2,counts.size(),stdin)!=counts.size() || fread(a.data(),2,a.size(),stdin)!=a.size())return 2;
    std::vector<int> pt(K),nt(K),mt(K);
    for(int i=0;i<L;++i){int g=a[5*i];pt[g]+=a[5*i+1];nt[g]+=a[5*i+2];mt[g]+=a[5*i+3];}
    std::vector<double> out(B*6);
    for(int r=0;r<B;++r){
        auto w=counts.data()+r*K;
        int P=0,N=0,M=0;
        for(int g=0;g<K;++g){P+=pt[g]*w[g];N+=nt[g]*w[g];M+=mt[g]*w[g];}
        if(P==0 || N==0 || M==0)return 3;
        double ap=0,auc=0,m80=-1,rec[3]={},target[3]={N/200.,N/100.,N/50.};
        int p=0,n=0,m=0,ix=0;
        for(int i=0;i<L;){
            int dp=0,dn=0,dm=0;
            do {
                auto v=a.data()+5*i;
                const int u=w[v[0]];
                dp+=v[1]*u;dn+=v[2]*u;dm+=v[3]*u;
                ++i;
                if(v[4])break;
            }while(i<L);
            while(ix<3 && n+dn>target[ix]){
                rec[ix]=100.*(p+dp*(target[ix]-n)/dn)/P;
                ++ix;
            }
            if(m80<0 && 5LL*(p+dp)>=4LL*P)m80=100.*(m+dm*(.8*P-p)/dp)/M;
            auc+=(p+.5*dp)*dn;
            p+=dp;n+=dn;m+=dm;
            if(dp)ap+=double(dp)*p/(p+n);
        }
        if(ix!=3 || m80<0)return 4;
        double* row=out.data()+6*r;
        row[0]=100.*ap/P;row[1]=100.*auc/P/N;
        for(int k=0;k<3;++k)row[2+k]=rec[k];
        row[5]=m80;
    }
    return fwrite(out.data(),sizeof(double),out.size(),stdout)==out.size()?0:5;
}
