// Optional differential-test driver. Nothing runs during the optimization task.
#define main search_program_main
#include "miller_rabin.cu"
#undef main
#include <iostream>
#include <string>

struct TestInput { Factor n,a,b; Number e; uint32_t base; int s; };
struct TestOutput { Factor product,power; int signature; };
__global__ void arithmetic_test(const TestInput* in, TestOutput* out, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    TestInput v=in[i]; Montgomery<6> ctx(v.n);
    Factor one{}; one.v[0]=1;
    Factor ar=ctx.mul(v.a,ctx.r2), br=ctx.mul(v.b,ctx.r2);
    out[i].product=ctx.mul(ctx.mul(ar,br),one);
    out[i].power=ctx.mul(ctx.power(v.base,v.e),one);
    out[i].signature=ctx.signature(v.base,v.e,v.s);
}
template<int K> bool read_hex(UInt<K>& value) {
    std::string s; if (!(std::cin>>s) || s.empty() || s.size()>8*K) return false;
    for (char c:s) if (!((c>='0' && c<='9') || (c>='a' && c<='f'))) return false;
    int limb=0;
    while (!s.empty()) {
        size_t pos=s.size()>8?s.size()-8:0;
        value.v[limb++]=uint32_t(std::stoul(s.substr(pos),nullptr,16));
        s.resize(pos);
    }
    return true;
}
int main() {
    int count=0; if (!(std::cin>>count) || count<1 || count>100000) return 1;
    std::vector<TestInput> in(count);
    for (auto& v:in) {
        if (!read_hex(v.n) || !read_hex(v.a) || !read_hex(v.b) || !read_hex(v.e) ||
            !(std::cin>>v.base>>v.s)) return 1;
        Factor base{}; base.v[0]=v.base;
        if (!(v.n.v[0]&1) || compare(v.n,base)<=0 || compare(v.a,v.n)>=0 ||
            compare(v.b,v.n)>=0 || v.s<1 || v.s>576) return 1;
    }
    TestInput* di=nullptr; TestOutput* dout=nullptr;
    CUDA(cudaMalloc(&di,count*sizeof(TestInput))); CUDA(cudaMalloc(&dout,count*sizeof(TestOutput)));
    CUDA(cudaMemcpy(di,in.data(),count*sizeof(TestInput),cudaMemcpyHostToDevice));
    arithmetic_test<<<(count+127)/128,128>>>(di,dout,count); CUDA(cudaGetLastError());
    std::vector<TestOutput> out(count);
    CUDA(cudaMemcpy(out.data(),dout,count*sizeof(TestOutput),cudaMemcpyDeviceToHost));
    for (auto& v:out) {
        print_hex(v.product); std::printf(" "); print_hex(v.power);
        std::printf(" %d\n",v.signature);
    }
    CUDA(cudaFree(di)); CUDA(cudaFree(dout));
}
