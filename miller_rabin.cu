// nvcc -O3 -arch=sm_89 --extended-lambda -o miller_rabin.o miller_rabin.cu
// or `nvcc -O3 -arch=sm_89 --extended-lambda -ccbin=/usr/bin/g++ -o miller_rabin miller_rabin.cu`
// RTX 4090 uses sm_89. Adjust -arch to your GPU if needed.
// This program searches for a 512-bit composite that passes MR for given bases.

// NOTE: This is a baseline demo. For CTF use, tweak the small-prime pool,
// the MR bases, and the construction heuristic until you get practical hit rates.

#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>

#define LIMBS 8  // 8 * 64 = 512 bits
#define THREADS_PER_BLOCK 256
#define GRID_BLOCKS  9216  // adjust based on GPU; 9216*256 ~ 2.36M threads

// ---------------------------- Utilities ----------------------------

__device__ __forceinline__ uint64_t rotr64(uint64_t x, unsigned r) {
    return (x >> r) | (x << (64 - r));
}

// Simple per-thread RNG (xoroshiro128+) for reproducibility and speed.
struct RNG {
    uint64_t s0, s1;
    __device__ RNG(uint64_t seed, uint64_t seq) {
        // splitmix64 to init
        auto splitmix64 = [](uint64_t &x)->uint64_t {
            uint64_t z = (x += 0x9e3779b97f4a7c15ull);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            return z ^ (z >> 31);
        };
        uint64_t x = seed ^ (seq * 0x9e3779b97f4a7c15ull);
        s0 = splitmix64(x);
        s1 = splitmix64(x);
    }
    __device__ inline uint64_t next() {
        uint64_t s0_ = s0;
        uint64_t s1_ = s1;
        uint64_t result = s0_ + s1_;
        s1_ ^= s0_;
        s0 = rotr64(s0_, 24) ^ s1_ ^ (s1_ << 16);
        s1 = rotr64(s1_, 37);
        return result;
    }
    __device__ inline uint32_t next_u32() {
        return static_cast<uint32_t>(next() & 0xffffffffull);
    }
};

// ---------------------------- 512-bit type ----------------------------

struct u512 {
    uint64_t v[LIMBS]; // little-endian limbs v[0]=least significant

    __device__ inline void set_u64(uint64_t x) {
        v[0] = x;
        #pragma unroll
        for (int i=1;i<LIMBS;i++) v[i]=0;
    }
    __device__ inline void set_one() { set_u64(1); }
    __device__ inline void set_zero(){
        #pragma unroll
        for(int i=0;i<LIMBS;i++) v[i]=0;
    }

    __device__ inline bool is_zero() const {
        #pragma unroll
        for (int i=0;i<LIMBS;i++) if (v[i]) return false;
        return true;
    }
    __device__ inline bool is_odd() const { return v[0] & 1ull; }

    __device__ inline int cmp(const u512 &b) const {
        for (int i=LIMBS-1;i>=0;i--) {
            if (v[i] < b.v[i]) return -1;
            if (v[i] > b.v[i]) return 1;
        }
        return 0;
    }

    __device__ inline void add(const u512 &b) {
        unsigned __int128 carry = 0;
        #pragma unroll
        for (int i=0;i<LIMBS;i++) {
            unsigned __int128 sum = (unsigned __int128)v[i] + b.v[i] + carry;
            v[i] = (uint64_t)sum;
            carry = sum >> 64;
        }
    }

    __device__ inline bool sub(const u512 &b) {
        // returns borrow
        unsigned __int128 borrow = 0;
        #pragma unroll
        for (int i=0;i<LIMBS;i++) {
            unsigned __int128 ai = v[i];
            unsigned __int128 bi = b.v[i] + borrow;
            unsigned __int128 diff = (ai >= bi) ? (ai - bi) : (((__uint128_t)1<<64) + ai - bi);
            borrow = (ai < bi);
            v[i] = (uint64_t)diff;
        }
        return (bool)borrow;
    }

    __device__ inline void rshift1() {
        uint64_t carry = 0;
        for (int i=LIMBS-1;i>=0;i--) {
            uint64_t new_carry = v[i] & 1ull;
            v[i] = (v[i] >> 1) | (carry << 63);
            carry = new_carry;
        }
    }
};

// ---------------------------- Small primes pool ----------------------------
// A compact pool of 32-bit primes (near 2^32 range and below). Extend if desired.
//__constant__ uint32_t SMALL_PRIMES[64] = {
//    4294967291u, 4294967279u, 4294967231u, 4294967197u, 4294967189u, 4294967187u, 4294967161u, 4294967143u,
//    4294967111u, 4294967087u, 4294967081u, 4294967061u, 4294967057u, 4294967029u, 4294967019u, 4294966997u,
//    4294966981u, 4294966963u, 4294966933u, 4294966923u, 4294966909u, 4294966901u, 4294966871u, 4294966867u,
//    4294966843u, 4294966813u, 4294966777u, 4294966769u, 4294966753u, 4294966727u, 4294966701u, 4294966697u,
//    4294966661u, 4294966649u, 4294966639u, 4294966621u, 4294966617u, 4294966613u, 4294966607u, 4294966583u,
//    4294966573u, 4294966567u, 4294966543u, 4294966531u, 4294966519u, 4294966507u, 4294966477u, 4294966467u,
//    4294966441u, 4294966429u, 4294966413u, 4294966401u, 4294966397u, 4294966393u, 4294966367u, 4294966337u,
//    4294966333u, 4294966311u, 4294966297u, 4294966277u, 4294966273u, 4294966267u, 4294966237u, 4294966219u
//};
__constant__ uint64_t SMALL_PRIMES[100] = {
    36893488147419103183ull ,36893488147419103153ull ,36893488147419103117ull ,36893488147419103091ull ,36893488147419103069ull ,36893488147419103003ull ,36893488147419102931ull ,36893488147419102887ull ,36893488147419102779ull ,36893488147419102739ull ,36893488147419102697ull ,36893488147419102583ull ,36893488147419102559ull ,36893488147419102557ull ,36893488147419102481ull ,36893488147419102389ull ,36893488147419102371ull ,36893488147419102361ull ,36893488147419102349ull ,36893488147419102281ull ,36893488147419102263ull ,36893488147419102253ull ,36893488147419102223ull ,36893488147419102179ull ,36893488147419102083ull ,36893488147419101993ull ,36893488147419101971ull ,36893488147419101951ull ,36893488147419101911ull ,36893488147419101893ull ,36893488147419101881ull ,36893488147419101873ull ,36893488147419101719ull ,36893488147419101641ull ,36893488147419101609ull ,36893488147419101603ull ,36893488147419101593ull ,36893488147419101567ull ,36893488147419101533ull ,36893488147419101489ull ,36893488147419101467ull ,36893488147419101329ull ,36893488147419101287ull ,36893488147419101213ull ,36893488147419101197ull ,36893488147419101147ull ,36893488147419101131ull ,36893488147419101059ull ,36893488147419101053ull ,36893488147419101047ull ,36893488147419101041ull ,36893488147419100979ull ,36893488147419100961ull ,36893488147419100931ull ,36893488147419100903ull ,36893488147419100837ull ,36893488147419100807ull ,36893488147419100789ull ,36893488147419100787ull ,36893488147419100741ull ,36893488147419100723ull ,36893488147419100651ull ,36893488147419100559ull ,36893488147419100537ull ,36893488147419100447ull ,36893488147419100399ull ,36893488147419100397ull ,36893488147419100363ull ,36893488147419100349ull ,36893488147419100321ull ,36893488147419100277ull ,36893488147419100273ull ,36893488147419100237ull ,36893488147419100163ull ,36893488147419100151ull ,36893488147419100147ull ,36893488147419100129ull ,36893488147419100123ull ,36893488147419100117ull ,36893488147419100111ull ,36893488147419100091ull ,36893488147419100019ull ,36893488147419100013ull ,36893488147419099947ull ,36893488147419099893ull ,36893488147419099829ull ,36893488147419099811ull ,36893488147419099809ull ,36893488147419099787ull ,36893488147419099743ull ,36893488147419099659ull ,36893488147419099631ull ,36893488147419099587ull ,36893488147419099529ull ,36893488147419099433ull ,36893488147419099407ull ,36893488147419099389ull ,36893488147419099319ull ,36893488147419099233ull ,36893488147419099197ull
};

// ---------------------------- Montgomery math ----------------------------
// We store modulus n and precompute n0' = -n^{-1} mod 2^64 (low-limb inverse).
// Montgomery radix R = 2^(64*LIMBS).
// The core is montgomery_mul which reduces a 1024-bit product back to 512-bit mod n.

struct mont_ctx {
    u512 n;        // modulus
    uint64_t n0inv; // n0' = -n^{-1} mod 2^64
    u512 r2;      // R^2 mod n
};

// Compute 64-bit modular inverse of n0 modulo 2^64 using extended Euclid (Hensel lift).
__device__ uint64_t mont_inv64(uint64_t n0) {
    // Newton–Raphson for inverse modulo 2^64: inv * n0 ≡ 1 (mod 2^64)
    uint64_t x = 1;
    // 6 iterations are enough for 64-bit
    for (int i=0;i<6;i++) x *= 2 - n0 * x;
    return ~x + 1; // -x mod 2^64
}

__device__ void big_from_u64(u512 &a, uint64_t x) { a.set_u64(x); }

// t += a*b (a,b are 64-bit), with carry across limbs
__device__ __forceinline__ void mulacc128(uint64_t a, uint64_t b, uint64_t &lo, uint64_t &hi) {
    unsigned long long lo_part = a * b;
    unsigned long long hi_part = __umul64hi(a, b);
    // accumulate into lo, hi with carry
    unsigned __int128 sum = (unsigned __int128)lo + lo_part;
    lo = (uint64_t)sum;
    unsigned __int128 carry = sum >> 64;
    hi = hi + hi_part + (uint64_t)carry;
}

__device__ void montgomery_reduce(uint64_t T[2*LIMBS], const mont_ctx &ctx, u512 &res) {
    uint64_t n0inv = ctx.n0inv;

    // For i = 0..k-1:
    for (int i=0; i<LIMBS; i++) {
        uint64_t m = T[i] * n0inv; // implicitly mod 2^64
        // T[i..i+k] += m * n[0..k]
        unsigned __int128 carry = 0;
        uint64_t c = 0;
        for (int j=0; j<LIMBS; j++) {
            unsigned __int128 prod = (unsigned __int128)m * ctx.n.v[j];
            unsigned __int128 sum  = (unsigned __int128)T[i+j] + (uint64_t)prod + (uint64_t)carry;
            T[i+j] = (uint64_t)sum;
            carry  = (prod >> 64) + (sum >> 64);
        }
        // add carry into T[i+k]
        unsigned __int128 sum2 = (unsigned __int128)T[i+LIMBS] + (uint64_t)carry;
        T[i+LIMBS] = (uint64_t)sum2;
        // ignore overflow beyond 2k
    }
    // res = T[k..2k-1]
    #pragma unroll
    for (int i=0;i<LIMBS;i++) res.v[i] = T[i+LIMBS];

    // if res >= n, res -= n
    if (res.cmp(ctx.n) >= 0) {
        res.sub(ctx.n);
    }
}

__device__ void montgomery_mul(const u512 &a, const u512 &b, const mont_ctx &ctx, u512 &res) {
    // Compute T = a*b (1024-bit)
    uint64_t T[2*LIMBS];
    #pragma unroll
    for (int i=0;i<2*LIMBS;i++) T[i]=0ull;

    for (int i=0;i<LIMBS;i++) {
        unsigned __int128 carry = 0;
        uint64_t c = 0;
        for (int j=0;j<LIMBS;j++) {
            unsigned __int128 prod = (unsigned __int128)a.v[i] * b.v[j];
            unsigned __int128 sum  = (unsigned __int128)T[i+j] + (uint64_t)prod + (uint64_t)carry;
            T[i+j] = (uint64_t)sum;
            carry  = (prod >> 64) + (sum >> 64);
        }
        // propagate carry
        unsigned __int128 sum2 = (unsigned __int128)T[i+LIMBS] + (uint64_t)carry;
        T[i+LIMBS] = (uint64_t)sum2;
    }

    montgomery_reduce(T, ctx, res);
}

__device__ void to_mont(const u512 &x, const mont_ctx &ctx, u512 &xr) {
    // xr = x * R^2 mod n, then one montgomery reduce to get x*R mod n
    montgomery_mul(x, ctx.r2, ctx, xr);
}

__device__ void from_mont(const u512 &xR, const mont_ctx &ctx, u512 &x) {
    // multiply by 1 to reduce back
    u512 one; one.set_one();
    u512 oneR;
    // Precompute 1*R mod n = (R mod n). We can get it by to_mont(1)
    montgomery_mul(xR, one, ctx, x); // because montgomery_mul already assumes inputs in Montgomery form
    // Note: This works because we keep "one" as Montgomery-one by building r2 accordingly (see ctx init).
}

// Modular exponentiation using Montgomery arithmetic: returns a^e mod n
__device__ void modexp(const u512 &a, const u512 &e, const mont_ctx &ctx, u512 &out) {
    u512 baseR; to_mont(a, ctx, baseR);
    u512 resR;  // Montgomery one:
    // Compute 1 in Montgomery domain: to_mont(1)
    u512 one; one.set_one();
    to_mont(one, ctx, resR);

    for (int i=LIMBS-1;i>=0;i--) {
        uint64_t limb = e.v[i];
        for (int b=63;b>=0;b--) {
            // square
            montgomery_mul(resR, resR, ctx, resR);
            // multiply if bit set
            if ((limb >> b) & 1ull) {
                montgomery_mul(resR, baseR, ctx, resR);
            }
        }
    }
    // Convert back from Montgomery:
    // Multiply by 1 to remove the extra R factor:
    u512 oneR; to_mont(one, ctx, oneR);
    montgomery_mul(resR, one, ctx, out); // out = resR * 1 (removes R)
}

// Compute R^2 mod n for Montgomery.
__device__ void mont_init(u512 n, mont_ctx &ctx) {
    ctx.n = n;
    ctx.n0inv = mont_inv64(n.v[0]);

    // Compute R^2 mod n: start with R^2 as (0 mod n) then set as needed.
    // We can compute R^2 by ( (2^(64*LIMBS))^2 mod n ) = 0 with naive approach.
    // Instead, compute R^2 by repeated doubling mod n.
    // Simpler: compute (1 << (64*LIMBS*2)) mod n via shifting is not feasible directly.
    // We'll compute R^2 by modular exponentiation of 2 with exponent 128*LIMBS, which is fine once per thread.

    // Build e = 128*LIMBS
    u512 two; two.set_u64(2);
    u512 e;   e.set_zero();
    // e = 64 * 2 * LIMBS = 128*LIMBS
    // We'll raise using repeated squaring to get 2^(64*LIMBS) first (=R), then square to get R^2.
    // Build exponent for R: 64*LIMBS
    uint64_t expR = 64ull * LIMBS;
    e.set_zero();
    // e = expR
    e.v[0] = expR;

    // We need modexp in standard domain; but modexp uses Montgomery which depends on r2... circular.
    // Workaround: compute R and R^2 by classical long multiplication mod n (slow, but done once).
    // To keep code compact, we use a simple shift-and-reduce method:

    // Compute R mod n as (0 ... 0) which is 2^(64*LIMBS) ≡ 0 mod n; not useful.
    // Better approach: build r2 by computing ( (1<<64)^(2*LIMBS) mod n ) using classic modular multiplication.

    // We'll do classic modular exponent with schoolbook mult & Barrett-like naive reduction (slow but once).
    // Implement minimal classic modmul for setup only:

    auto classic_addmod = [] __device__ (u512 &a, const u512 &b, const u512 &mod) {
        unsigned __int128 carry=0;
        for (int i=0;i<LIMBS;i++) {
            unsigned __int128 s = (unsigned __int128)a.v[i] + b.v[i] + carry;
            a.v[i] = (uint64_t)s;
            carry = s >> 64;
        }
        if (a.cmp(mod)>=0) a.sub(mod);
    };

    auto classic_mulmod = [] __device__ (const u512 &x, const u512 &y, const u512 &mod, u512 &r) {
        uint64_t T[2*LIMBS];
        #pragma unroll
        for (int i=0;i<2*LIMBS;i++) T[i]=0ull;

        for (int i=0;i<LIMBS;i++) {
            unsigned __int128 carry=0;
            for (int j=0;j<LIMBS;j++) {
                unsigned __int128 prod = (unsigned __int128)x.v[i]*y.v[j];
                unsigned __int128 sum  = (unsigned __int128)T[i+j] + (uint64_t)prod + (uint64_t)carry;
                T[i+j] = (uint64_t)sum;
                carry  = (prod >> 64) + (sum >> 64);
            }
            unsigned __int128 sum2 = (unsigned __int128)T[i+LIMBS] + (uint64_t)carry;
            T[i+LIMBS] = (uint64_t)sum2;
        }
        // simple modulo by repeated subtraction (two times max)
        // Copy high half
        u512 tmp;
        for (int i=0;i<LIMBS;i++) tmp.v[i] = T[i+LIMBS];
        // Now while tmp >= mod, subtract once or twice (rarely more)
        if (tmp.cmp(mod)>=0) tmp.sub(mod);
        if (tmp.cmp(mod)>=0) tmp.sub(mod);
        r = tmp;
    };

    // Compute R = 2^(64*LIMBS) mod n via repeated squaring of 2
    u512 base; base.set_u64(2);
    u512 R; R.set_one();
    uint64_t k = 64ull * LIMBS;
    while (k) {
        if (k & 1ull) { u512 tmp; classic_mulmod(R, base, n, tmp); R = tmp; }
        u512 tmp; classic_mulmod(base, base, n, tmp); base = tmp;
        k >>= 1ull;
    }
    // ctx.r2 = R^2 mod n
    u512 r2; classic_mulmod(R, R, n, r2);
    ctx.r2 = r2;
}

// ---------------------------- Miller–Rabin ----------------------------

// Writes n-1 = 2^s * d (d odd). Returns s and d.
__device__ void decompose_nm1(const u512 &n, int &s, u512 &d) {
    // d = n-1
    d = n;
    // subtract 1
    for (int i=0;i<LIMBS;i++) {
        if (d.v[i] > 0) { d.v[i]--; break; }
        d.v[i] = ~0ull; // borrow
    }
    s = 0;
    while ((d.v[0] & 1ull)==0) {
        d.rshift1();
        s++;
    }
}

// assume: modexp(a, d, ctx, x) returns x in plain representation
// and helper u512 one; u512 nm1; decompose_nm1 already available

__device__ bool mr_base_check(const u512 &n, uint64_t a_small) {
    // trivial small-n handling omitted for brevity
    u512 a; a.set_u64(a_small);

    mont_ctx ctx;
    mont_init(n, ctx);           // build montgomery context for this modulus

    int s; u512 d;
    decompose_nm1(n, s, d);      // writes d = (n-1)/2^s

    // x = a^d mod n  (plain value)
    u512 x;
    modexp(a, d, ctx, x);

    // one and nm1 (plain) ready for comparison
    u512 one; one.set_one();
    u512 nm1 = n;
    // compute nm1 = n - 1
    for (int i=0;i<LIMBS;i++) {
        if (nm1.v[i]) { nm1.v[i]--; break; }
        nm1.v[i] = ~0ull;
    }

    if (x.cmp(one) == 0 || x.cmp(nm1) == 0) {
        return true;
    }

    // --------- FIX: convert x to Montgomery form, then square in Mont domain ----------
    u512 xR;
    to_mont(x, ctx, xR);   // xR = x * R mod n

    for (int r = 1; r < s; ++r) {
        montgomery_mul(xR, xR, ctx, xR);   // xR = xR^2 (still Montgomery)

        // convert to plain for comparison
        u512 xplain;
        from_mont(xR, ctx, xplain);        // xplain = xR * R^{-1} = current x^2^r mod n
        if (xplain.cmp(nm1) == 0) return true;
    }

    return false;
}

// __device__ bool mr_base_check(const u512 &n, uint64_t a_small) {
//     // Handle trivial cases
//     if (n.v[0] == a_small && n.is_zero()==false) return true; // n == a
//     // If gcd(a,n) != 1, reject (we only test coprime bases here; candidate is odd composite).
//     // For speed, rely on construction (n is odd and product of odd primes).
//     // Convert a_small to big
//     u512 a; a.set_u64(a_small);

//     mont_ctx ctx;
//     mont_init(n, ctx);

//     int s; u512 d;
//     decompose_nm1(n, s, d);

//     // x = a^d mod n
//     u512 x;
//     modexp(a, d, ctx, x);

//     // if x == 1 or x == n-1 => pass
//     u512 nm1 = n; // nm1 = n-1
//     for (int i=0;i<LIMBS;i++) { if (nm1.v[i]) { nm1.v[i]--; break; } nm1.v[i]=~0ull; }
//     if (x.is_zero()==false && (x.cmp(nm1)==0 || x.cmp(u512{.v={1,0,0,0,0,0,0,0}})==0)) {
//         if (x.cmp(u512{.v={1,0,0,0,0,0,0,0}})==0) {
//             // ok
//         }
//         return true;
//     }
//     // repeat s-1 times: x = x^2 mod n; if x == n-1 => pass
//     for (int r=1; r<s; r++) {
//         montgomery_mul(x, x, ctx, x);
//         if (x.cmp(nm1)==0) return true;
//     }
//     return false; // composite wrt base a
// }

// device function that assumes mont_ctx & d & s & nm1 are computed already
__device__ bool mr_base_check_with_ctx(const u512 &n, const mont_ctx &ctx, 
                                       const u512 &d, int s, const u512 &nm1,
                                       uint64_t a_small) {
    u512 a; a.set_u64(a_small);
    u512 x;
    modexp(a, d, ctx, x);           // modexp uses mont arithmetic; returns plain

    u512 one; one.set_one();
    if (x.cmp(one) == 0 || x.cmp(nm1) == 0) return true;

    u512 xR; to_mont(x, ctx, xR);
    for (int r=1;r<s;r++){
        montgomery_mul(xR, xR, ctx, xR);
        u512 xplain; from_mont(xR, ctx, xplain);
        if (xplain.cmp(nm1) == 0) return true;
    }
    return false;
}

__device__ bool miller_rabin_small_bases(const u512 &n) {
    if ((n.v[0] & 1ull)==0) return false;

    // compute context once:
    mont_ctx ctx; mont_init(n, ctx);

    int s; u512 d;
    decompose_nm1(n, s, d);

    u512 nm1 = n;
    for (int i=0;i<LIMBS;i++) {
        if (nm1.v[i]) { nm1.v[i]--; break; }
        nm1.v[i] = ~0ull;
    }

    const uint64_t bases[] = {2ull, 3ull, 5ull, 7ull, 11ull}; // include 11 if desired
    const int NB = 5;

    for (int i=0;i<NB;i++) {
        // optionally skip base if gcd(base, n) != 1
        if (!mr_base_check_with_ctx(n, ctx, d, s, nm1, bases[i])) return false;
    }
    return true;
}


// __device__ bool miller_rabin_small_bases(const u512 &n) {
//     // reject even or < 3
//     if ((n.v[0] & 1ull)==0) return false;

//     // const uint64_t bases[5] = {2ull, 3ull, 5ull, 7ull, 11ull};
//     const uint64_t bases[4] = {2ull, 3ull, 5ull, 7ull};
//     #pragma unroll
//     for (int i=0;i<4;i++) {
//         if (!mr_base_check(n, bases[i])) return false;
//     }
//     return true;
// }


// ---------------------------- Candidate construction ----------------------------

__device__ void mul_smallprime(u512 &x, uint32_t p) {
    // x *= p  (p fits 32 bits)
    unsigned __int128 carry = 0;
    for (int i=0;i<LIMBS;i++) {
        unsigned __int128 prod = (unsigned __int128)x.v[i] * p + carry;
        x.v[i] = (uint64_t)prod;
        carry = prod >> 64;
    }
    // overflow beyond 512 ignored (we test size externally)
}

__device__ int bitlen(const u512 &x) {
    for (int i=LIMBS-1;i>=0;i--) {
        if (x.v[i]) {
            return i*64 + (64 - __clzll(x.v[i]));
        }
    }
    return 0;
}

__device__ void make_composite_candidate(RNG &rng, u512 &n) {
    n.set_u64(1);
    // Multiply 12-18 random 32-bit primes; adjust counts for bit length target.
    int count = 12 + (rng.next_u32()%7); // 12..18
    for (int i=0;i<count;i++) {
        uint32_t idx = rng.next_u32() & 63;
        uint32_t p = SMALL_PRIMES[idx];
        mul_smallprime(n, p);
    }
    // Top-up until near 512 bits
    while (bitlen(n) < 512) {
        uint32_t idx = rng.next_u32() & 63;
        mul_smallprime(n, SMALL_PRIMES[idx]);
        if (bitlen(n) > 520) break; // avoid runaway
    }
    // Make sure it's odd (it should be, as primes are odd). Just in case:
    if ((n.v[0] & 1ull)==0) n.v[0] |= 1ull;
}

// ---------------------------- Kernel ----------------------------

__global__ void search_kernel(uint64_t seed, int *found_flag, u512 *result_out) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomicAdd(found_flag, 0) != 0) return;

    RNG rng(seed, (uint64_t)gid);

    for (int iter=0; iter<100000; iter++) { // each thread tries many candidates
        if (atomicAdd(found_flag, 0) != 0) return;

        u512 cand;
        make_composite_candidate(rng, cand);

        int bl = bitlen(cand);
        if (bl < 508 || bl > 520) continue; // filter to ~512 bits

        // Miller–Rabin on GPU for small bases
        if (miller_rabin_small_bases(cand)) {
            if (atomicCAS(found_flag, 0, 1) == 0) {
                // write result
                *result_out = cand;
            }
            return;
        }
    }
}

// ---------------------------- Host ----------------------------

int main() {
    int *d_found;
    u512 *d_res;
    cudaMalloc(&d_found, sizeof(int));
    cudaMalloc(&d_res, sizeof(u512));
    cudaMemset(d_found, 0, sizeof(int));

    uint64_t seed = 0xdeadbeefcafebabeull ^ (uint64_t)time(nullptr);

    search_kernel<<<GRID_BLOCKS, THREADS_PER_BLOCK>>>(seed, d_found, d_res);
    cudaDeviceSynchronize();

    int h_found=0;
    cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost);

    if (!h_found) {
        // In case first pass didn’t hit, you can relaunch or increase iterations/grid size.
        fprintf(stderr, "No candidate found in first sweep. Try increasing grid/iters.\n");
    } else {
        u512 h;
        cudaMemcpy(&h, d_res, sizeof(u512), cudaMemcpyDeviceToHost);
        // Print as hex
        printf("Found 512-bit composite passing MR bases [2,3,5,7,11]:\n0x");
        for (int i=LIMBS-1;i>=0;i--) {
            printf("%016llx", (unsigned long long)h.v[i]);
        }
        printf("\n");
    }

    cudaFree(d_found);
    cudaFree(d_res);
    return 0;
}
