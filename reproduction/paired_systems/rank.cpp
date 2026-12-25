// Optional fast path. Input consists of source counts for each draw and
// [group,positive,negative] for each clip, already sorted by decreasing score.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
int main(int argc, char **argv){
  if(argc!=4) return 1;
#ifdef _WIN32
  _setmode(_fileno(stdin),_O_BINARY);
  _setmode(_fileno(stdout),_O_BINARY);
#endif
  const int B=std::atoi(argv[1]), K=std::atoi(argv[2]), n=std::atoi(argv[3]);
  std::vector<uint16_t> w(B*K), clips(3*n);
  std::vector<double> out(2*B);
  if(fread(w.data(),2,w.size(),stdin)!=w.size() ||
     fread(clips.data(),2,clips.size(),stdin)!=clips.size()) return 2;
  std::vector<int> neg(K,0);
  for(int i=0;i<3*n;i+=3) neg[clips[i]]+=clips[i+2];
  #pragma omp parallel for schedule(static)
  for(int j=0;j<B;++j){
    const uint16_t *weights=w.data()+j*K;
    int totalneg=0, p=0, q=0;
    for(int k=0;k<K;++k) totalneg+=neg[k]*weights[k];
    double area=0, at1=-1;
    for(int i=0;i<3*n;i+=3){
      int u=weights[clips[i]], a=u*clips[i+1], b=u*clips[i+2];
      p+=a; q+=b;
      if(a) area+=double(p)*a/(p+q);
      // Right edge of vertical segments. Interpolate only at the first
      // jump strictly past 1%, including both labels of a boundary clip.
      if(at1<0 && 100LL*q>totalneg)
        at1=p-(q-totalneg/100.)*a/b;
    }
    out[2*j]=100*area/p; out[2*j+1]=100*at1/p;
  }
  return fwrite(out.data(),sizeof(double),out.size(),stdout)==out.size()?0:3;
}
