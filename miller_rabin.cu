// SPDX-License-Identifier: GPL-3.0-or-later
// Build: nvcc -O3 -std=c++17 -arch=sm_89 -Xptxas=-v -o miller_rabin miller_rabin.cu
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <csignal>
#include <chrono>
#include <vector>

#define HD __host__ __device__
template<int K> struct UInt { uint32_t v[K]{}; };
using Factor = UInt<6>;
using Number = UInt<18>; // Keep all product bits; reject anything outside 512 bits.

template<int K> HD int compare(const UInt<K>& a, const UInt<K>& b) {
    for (int i=K-1; i>=0; --i) {
        if (a.v[i]!=b.v[i]) return a.v[i]<b.v[i] ? -1 : 1;
    }
    return 0;
}
template<int K> HD uint32_t subtract(UInt<K>& a, const UInt<K>& b) {
    uint64_t borrow=0;
    for (int i=0; i<K; ++i) {
        uint64_t rhs=uint64_t(b.v[i])+borrow;
        uint32_t old=a.v[i];
        a.v[i]=uint32_t(uint64_t(old)-rhs);
        borrow=uint64_t(old)<rhs;
    }
    return uint32_t(borrow);
}
template<int K> HD uint32_t add(UInt<K>& a, const UInt<K>& b) {
    uint64_t c=0;
    for (int i=0; i<K; ++i) {
        c+=uint64_t(a.v[i])+b.v[i];
        a.v[i]=uint32_t(c); c>>=32;
    }
    return uint32_t(c);
}
template<int K> HD uint32_t multiply_small(UInt<K>& a, uint32_t b) {
    uint64_t c=0;
    for (int i=0; i<K; ++i) {
        c=uint64_t(a.v[i])*b+c; a.v[i]=uint32_t(c); c>>=32;
    }
    return uint32_t(c);
}
template<int K> HD uint32_t remainder(const UInt<K>& a, uint32_t p) {
    uint64_t r=0;
    for (int i=K-1; i>=0; --i) r=((r<<32)|a.v[i])%p;
    return uint32_t(r);
}
template<int K> HD void shift_right(UInt<K>& a) {
    uint32_t c=0;
    for (int i=K-1; i>=0; --i) {
        uint32_t next=a.v[i]&1u;
        a.v[i]=(a.v[i]>>1)|(c<<31); c=next;
    }
}
template<int A, int B> HD UInt<A+B> product(const UInt<A>& a, const UInt<B>& b) {
    UInt<A+B> out{};
    for (int i=0; i<A; ++i) {
        uint64_t c=0;
        for (int j=0; j<B; ++j) {
            // The maximum sum is exactly 2^64-1.
            c=uint64_t(a.v[i])*b.v[j]+out.v[i+j]+c;
            out.v[i+j]=uint32_t(c); c>>=32;
        }
        out.v[i+B]=uint32_t(c);
    }
    return out;
}

template<int K> struct Montgomery {
    UInt<K> n, one, minus_one, r2;
    uint32_t inverse;

    __device__ explicit Montgomery(const UInt<K>& modulus): n(modulus) {
        uint32_t inv=1;
        #pragma unroll
        for (int i=0; i<5; ++i) inv*=2u-n.v[0]*inv;
        inverse=0u-inv;
        one.v[0]=1;
        // Exact modular doubling, including the radix carry.
        for (int i=0; i<32*K; ++i) twice(one);
        minus_one=n;
        subtract(minus_one, one);
        r2=one;
        for (int i=0; i<32*K; ++i) twice(r2);
    }
    __device__ void twice(UInt<K>& x) const {
        UInt<K> copy=x;
        uint32_t carry=add(x, copy);
        if (carry || compare(x,n)>=0) subtract(x,n);
    }
    __device__ UInt<K> mul(const UInt<K>& a, const UInt<K>& b) const {
        // CIOS Montgomery multiplication. Two guard words retain every carry.
        uint32_t t[K+2]={};
        for (int i=0; i<K; ++i) {
            uint64_t c=0;
            #pragma unroll
            for (int j=0; j<K; ++j) {
                c=uint64_t(a.v[j])*b.v[i]+t[j]+c;
                t[j]=uint32_t(c); c>>=32;
            }
            uint64_t z=uint64_t(t[K])+c;
            t[K]=uint32_t(z); t[K+1]+=uint32_t(z>>32);
            uint32_t q=t[0]*inverse;
            c=0;
            #pragma unroll
            for (int j=0; j<K; ++j) {
                c=uint64_t(q)*n.v[j]+t[j]+c;
                t[j]=uint32_t(c); c>>=32;
            }
            z=uint64_t(t[K])+c;
            t[K]=uint32_t(z); t[K+1]+=uint32_t(z>>32);
            #pragma unroll
            for (int j=0; j<=K; ++j) t[j]=t[j+1];
            t[K+1]=0;
        }
        UInt<K> out{};
        #pragma unroll
        for (int j=0; j<K; ++j) out.v[j]=t[j];
        // REDC(a*b) < 2*n for reduced inputs, so one subtraction suffices.
        if (t[K] || compare(out,n)>=0) subtract(out,n);
        return out;
    }
    template<int E> __device__ UInt<K> power(uint32_t base, const UInt<E>& exponent) const {
        UInt<K> plain{}; plain.v[0]=base; // All search moduli exceed every base.
        UInt<K> table[4];
        table[0]=one; table[1]=mul(plain,r2);
        table[2]=mul(table[1],table[1]); table[3]=mul(table[2],table[1]);
        int top=E-1;
        while (top>0 && exponent.v[top]==0) --top;
        int pair=15;
        while (pair>0 && ((exponent.v[top]>>(2*pair))&3u)==0) --pair;
        UInt<K> x=table[(exponent.v[top]>>(2*pair))&3u];
        --pair;
        for (int i=top; i>=0; --i) {
            for (int j=pair; j>=0; --j) {
                x=mul(x,x); x=mul(x,x);
                uint32_t digit=(exponent.v[i]>>(2*j))&3u;
                if (digit) x=mul(x,table[digit]);
            }
            pair=15;
        }
        return x;
    }
    template<int E> __device__ int signature(uint32_t base, const UInt<E>& d, int s) const {
        UInt<K> x=power(base,d);
        if (compare(x,one)==0) return 0;
        for (int r=0; r<s; ++r) {
            if (compare(x,minus_one)==0) return r+1;
            if (compare(x,one)==0) return -1;
            if (r+1<s) x=mul(x,x);
        }
        return -1;
    }
};

constexpr uint32_t STEP=4620; // 2^2 * 3 * 5 * 7 * 11.
// Edit only this list and rebuild; count, device storage, and output follow it.
constexpr uint32_t BASES[]={2,3,5,7,11};
constexpr int BASE_COUNT=int(sizeof(BASES)/sizeof(BASES[0]));
constexpr bool valid_bases() {
    for (uint32_t base:BASES) if (base<2) return false;
    return BASE_COUNT>0;
}
static_assert(valid_bases(),"BASES must contain at least one uint32_t base >= 2");
__device__ __constant__ uint32_t DEVICE_BASES[BASE_COUNT];
__device__ __constant__ uint32_t SIEVE[1024];
static_assert(sizeof(BASES)+sizeof(SIEVE)<=64*1024,
              "Base and sieve tables exceed CUDA constant memory");
// STEP stays fixed so existing candidate indices keep their meaning.
// Its residue heuristic targets 3,5,7,11; other bases are still checked exactly.

HD Factor make_m(const Factor& origin, uint64_t index) {
    Factor offset{}; offset.v[0]=uint32_t(index); offset.v[1]=uint32_t(index>>32);
    multiply_small(offset,STEP);
    add(offset,origin); // Bound: origin near 2^167 plus at most 4620*(2^64-1).
    return offset;
}
HD Factor make_factor(const Factor& m, uint32_t k) {
    Factor f=m; multiply_small(f,k);
    Factor one{}; one.v[0]=1; add(f,one);
    return f;
}

__global__ void sieve_kernel(Factor origin, uint64_t start, uint32_t count,
                             int prime_count, uint64_t* queue, uint32_t* size) {
    for (uint32_t i=blockIdx.x*blockDim.x+threadIdx.x; i<count;
         i+=blockDim.x*gridDim.x) {
        Factor m=make_m(origin,start+i);
        bool ok=true;
        for (int j=0; j<prime_count; ++j) {
            uint32_t p=SIEVE[j], r=remainder(m,p);
            if ((6*r+1)%p==0 || (12*r+1)%p==0 || (18*r+1)%p==0) {
                ok=false; break;
            }
        }
        // One atomic per surviving warp, with one queue slot per survivor.
        unsigned active=__activemask();
        unsigned mask=__ballot_sync(active,ok);
        if (ok) {
            unsigned lane=threadIdx.x&31u;
            int leader=__ffs(mask)-1;
            uint32_t slot=0;
            if (int(lane)==leader) slot=atomicAdd(size,uint32_t(__popc(mask)));
            slot=__shfl_sync(mask,slot,leader);
            unsigned below=mask&((1u<<lane)-1u);
            queue[slot+__popc(below)]=start+i;
        }
    }
}

struct Hit { uint64_t index; Factor m; Number n; };
__global__ void search_kernel(Factor origin, const uint64_t* queue, uint32_t count,
                              int* found, Hit* hit) {
    for (uint32_t i=blockIdx.x*blockDim.x+threadIdx.x; i<count;
         i+=blockDim.x*gridDim.x) {
        Factor m=make_m(origin,queue[i]);
        Factor factors[3]={make_factor(m,6),make_factor(m,12),make_factor(m,18)};
        Number n=product(product(factors[0],factors[1]),factors[2]);
        if (n.v[17] || n.v[16] || !(n.v[15]&0x80000000u)) continue;
        Number d=n, one{}; one.v[0]=1; subtract(d,one);
        int s=0;
        while (!(d.v[0]&1u)) { shift_right(d); ++s; }
        int expected[BASE_COUNT]={};
        bool ok=true;
        for (int f=0; f<3 && ok; ++f) {
            Montgomery<6> ctx(factors[f]);
            // Cheap base-2 probable-prime screen; a search restriction, not a proof.
            Factor fd=factors[f], fone{}; fone.v[0]=1; subtract(fd,fone);
            int fs=0;
            while (!(fd.v[0]&1u)) { shift_right(fd); ++fs; }
            if (ctx.signature(2,fd,fs)<0) { ok=false; break; }
            for (int b=0; b<BASE_COUNT; ++b) {
                // Use the FULL exponent d, even if a factor is only probable prime.
                int sig=ctx.signature(DEVICE_BASES[b],d,s);
                if (sig<0 || (f && sig!=expected[b])) { ok=false; break; }
                expected[b]=sig;
            }
        }
        // Pairwise coprime factors + matching signatures is exactly MR modulo n.
        // Publication is observed only after the kernel completes.
        if (ok && atomicCAS(found,0,1)==0) *hit=Hit{queue[i],m,n};
    }
}

static volatile std::sig_atomic_t interrupted=0;
static void stop(int) { interrupted=1; }
static void check(cudaError_t code, const char* operation) {
    if (code!=cudaSuccess) {
        std::fprintf(stderr,"%s: %s\n",operation,cudaGetErrorString(code));
        std::exit(1);
    }
}
#define CUDA(call) check((call),#call)
static uint64_t parse(const char* text) {
    if (!text[0] || text[0]=='-') { std::fprintf(stderr,"Invalid integer\n"); std::exit(1); }
    errno=0; char* end=nullptr;
    unsigned long long n=std::strtoull(text,&end,10);
    if (errno || *end) { std::fprintf(stderr,"Invalid integer: %s\n",text); std::exit(1); }
    return uint64_t(n);
}
template<int K> void print_hex(const UInt<K>& x) {
    int i=K-1; while (i>0 && !x.v[i]) --i;
    std::printf("0x%x",x.v[i--]);
    for (; i>=0; --i) std::printf("%08x",x.v[i]);
}

int main(int argc, char** argv) {
    if (argc>5) {
        std::fprintf(stderr,"Usage: %s [start=0] [batches=100] [batch=262144] [threads=128]\n",argv[0]);
        return 1;
    }
    uint64_t start=argc>1?parse(argv[1]):0, batches=argc>2?parse(argv[2]):100;
    uint64_t batch_arg=argc>3?parse(argv[3]):262144, threads_arg=argc>4?parse(argv[4]):128;
    if (!batches || batch_arg<32 || batch_arg>(1u<<24) ||
        (threads_arg!=64 && threads_arg!=128 && threads_arg!=256) ||
        batches>(UINT64_MAX-start)/batch_arg) {
        std::fprintf(stderr,"Invalid range, batch size, or threads (64/128/256).\n"); return 1;
    }
    uint32_t batch=uint32_t(batch_arg); int threads=int(threads_arg);
    Factor origin{}; origin.v[5]=1u<<7; // 2^167.
    uint32_t rem=remainder(origin,STEP);
    Factor delta{}; delta.v[0]=(2310+STEP-rem)%STEP; add(origin,delta);
    // m == 2310 (mod 4620): v2(m)=1; 3,5,7,11 divide m.
    std::vector<uint32_t> primes;
    for (uint32_t p=13; p<4096; p+=2) {
        bool prime=true;
        for (uint32_t d=3; d*d<=p; d+=2) if (p%d==0) { prime=false; break; }
        if (prime) primes.push_back(p);
    }
    if (primes.size()>1024) { std::fprintf(stderr,"Sieve table too large\n"); return 1; }
    CUDA(cudaMemcpyToSymbol(SIEVE,primes.data(),primes.size()*sizeof(uint32_t)));
    CUDA(cudaMemcpyToSymbol(DEVICE_BASES,BASES,sizeof(BASES)));
    int device=0; CUDA(cudaGetDevice(&device));
    cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,device));
    int active=0; CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,search_kernel,threads,0));
    if (!active) { std::fprintf(stderr,"No resident blocks for this configuration\n"); return 1; }
    int blocks=prop.multiProcessorCount*active*4;
    std::fprintf(stderr,"GPU=%s blocks=%d threads=%d; bases=",prop.name,blocks,threads);
    for (int b=0; b<BASE_COUNT; ++b)
        std::fprintf(stderr,"%s%u",b?",":"",BASES[b]);
    std::fprintf(stderr,"\n");
    uint64_t* queue=nullptr; uint32_t* size=nullptr; int* found=nullptr; Hit* hit=nullptr;
    CUDA(cudaMalloc(&queue,size_t(batch)*sizeof(uint64_t)));
    CUDA(cudaMalloc(&size,sizeof(uint32_t)));
    CUDA(cudaMalloc(&found,sizeof(int)));
    CUDA(cudaMalloc(&hit,sizeof(Hit)));
    std::signal(SIGINT,stop);
    bool success=false;
    for (uint64_t b=0; b<batches && !interrupted; ++b) {
        auto begin=std::chrono::steady_clock::now();
        CUDA(cudaMemset(size,0,sizeof(uint32_t)));
        CUDA(cudaMemset(found,0,sizeof(int)));
        sieve_kernel<<<blocks,threads>>>(origin,start,batch,int(primes.size()),queue,size);
        CUDA(cudaGetLastError());
        uint32_t survivors=0;
        CUDA(cudaMemcpy(&survivors,size,sizeof(survivors),cudaMemcpyDeviceToHost));
        if (survivors) {
            search_kernel<<<blocks,threads>>>(origin,queue,survivors,found,hit);
            CUDA(cudaGetLastError());
        }
        int hfound=0;
        CUDA(cudaMemcpy(&hfound,found,sizeof(hfound),cudaMemcpyDeviceToHost));
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        std::fprintf(stderr,"start=%llu candidates=%u sieve_survivors=%u seconds=%.3f candidates/s=%.1f next_start=%llu\n",
            (unsigned long long)start,batch,survivors,seconds,batch/seconds,
            (unsigned long long)(start+batch));
        start+=batch;
        if (hfound) {
            Hit h{}; CUDA(cudaMemcpy(&h,hit,sizeof(h),cudaMemcpyDeviceToHost));
            std::printf("{\"index\":%llu,\"m\":\"",(unsigned long long)h.index);
            print_hex(h.m); std::printf("\",\"n\":\""); print_hex(h.n);
            std::printf("\",\"factors\":[");
            for (int f=0; f<3; ++f) {
                if (f) std::printf(",");
                std::printf("\""); print_hex(make_factor(h.m,6*(f+1))); std::printf("\"");
            }
            std::printf("],\"bases\":[");
            for (int b=0; b<BASE_COUNT; ++b)
                std::printf("%s%u",b?",":"",BASES[b]);
            std::printf("]}\n");
            success=true; break;
        }
    }
    CUDA(cudaFree(queue)); CUDA(cudaFree(size)); CUDA(cudaFree(found)); CUDA(cudaFree(hit));
    if (!success) std::fprintf(stderr,"No hit; resume with start=%llu\n",(unsigned long long)start);
    return success?0:(interrupted?130:2);
}
