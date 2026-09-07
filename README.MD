# 512-bit composites passing fixed Miller–Rabin bases

Experimental CUDA search for an **exactly 512-bit composite** passing the
strong Miller–Rabin test to **all bases 2, 3, 5, 7, 11**. Intended target:
RTX 4090 (sm_89), Pop!_OS 22.04, Ryzen 9 9950X.

**Status:** rewritten and statically reviewed; NOT compiled, executed, or
benchmarked during this change. No hit rate or speedup has been measured.
Run the optional arithmetic checks on your machine before a long search.
This is a fixed-base pseudoprime search, not a general attack on randomized MR.

## Build and search

Requires an NVIDIA driver and CUDA toolkit supporting sm_89 (CUDA 11.8 or
newer), plus a host compiler supported by that toolkit. Python checks use only
the standard library (Python 3.8+). No cuRAND, PyCryptodome, or GMP is required.

```sh
make
./miller_rabin 0 100 262144 128 > result.json
```

Arguments are `start_index batches candidates_per_batch threads_per_block`.
Defaults are `0 100 262144 128`. The thread count must be 64, 128, or 256;
batch size must be between 32 and 16777216. The program checks range overflow.
Launch geometry derives from the selected device's SM count and CUDA occupancy
API, rather than a fixed multi-million-thread grid.

Progress goes to stderr; a hit is a single JSON record on stdout containing
`n`, its three factors, `m`, the candidate index, and the tested bases.
Exit codes: 0 = hit, 2 = completed range with no hit, 130 = interrupted,
1 = invalid configuration or CUDA error. An empty result file means no hit.

Ctrl-C takes effect between batches. Resume using the printed `next_start`
or final `start` value with the same binary. A smaller batch improves interrupt
responsiveness. If the process is killed mid-batch, restart that batch's
`start` to avoid skipping work. Each candidate index identifies a unique m;
the first reported hit may differ with GPU scheduling.

After a hit:

```sh
python3 find_fake_prime.py result.json
```

The Python verifier independently checks the product, exact bit length, and
full-modulus MR using Python integers. The explicit factorization proves
compositeness even if one or more of the three factors are themselves composite.

## Why the new search is different

The old CUDA files had invalid Montgomery setup, discarded carries, oversized
integer literals, truncated products, and in the second entry point undefined
candidate-generation functions. The old Python search multiplied from 2 and
therefore always failed its own coprimality check for base 2.

The replacement constructs

```text
p = 6m + 1
q = 12m + 1
r = 18m + 1
n = p*q*r
m = origin + 4620*index
origin = smallest integer >= 2^167 congruent to 2310 modulo 4620
```

The factors are pairwise coprime: q-2p=-1, r-3p=-2 with p odd,
and 3q-2r=1. Multiplication retains all 576 output bits and accepts only
512-bit products; it never truncates a larger integer into a candidate.

When p, q, r are prime, this is Chernick's Carmichael construction.
For example, `n-1 = 36m(36m^2+11m+1)` is divisible by each factor minus one.
That guarantees the Fermat condition for coprime bases, **not** the strong
Miller–Rabin condition. The search still verifies every requested strong test.
The construction is a heuristic restriction; it is not an exhaustive search
of 512-bit composites and does not promise a hit in any particular range.

Here m has exactly one factor of 2 and is divisible by 3, 5, 7, 11.
Conditional on the factors being prime, quadratic reciprocity makes those
four odd bases quadratic residues modulo each factor. This removes some
incompatible order patterns. Base 2 still needs explicit checking.
The 64-bit index scans a finite interval near 2^167; exhaustion does not mean
no such composite exists.

## Exact CRT verification with smaller arithmetic

Write `n-1 = 2^s*d` with d odd. For each base and each factor, compute
`a^d mod factor` and record:

* signature 0 if the initial value is 1;
* signature r+1 if the first -1 appears after r squarings (0 <= r < s);
* failure otherwise.

A base passes modulo n exactly when all three signatures are identical and
nonnegative. A shared signature means the same MR stage is 1, or -1, modulo
all factors; the Chinese remainder theorem then gives that stage modulo n.
Conversely, a passing stage modulo n passes modulo every factor.
It is not sufficient for each factor to pass at an unrelated stage.

The GPU uses the **full d**, without reducing it modulo factor-1.
Thus this equivalence does not depend on proving the factors prime.
The main modular arithmetic operates on six 32-bit limbs (192-bit capacity),
rather than a 512-bit modulus. A schoolbook limb product has 36 multiplication
terms at this size versus 256 with sixteen 32-bit limbs. This is an operation
count comparison, not a measured overall speedup: three factors, setup,
sieving, and GPU occupancy also affect runtime.

## GPU pipeline

1. Sieve all three linear factors by primes from 13 through 4095.
   A warp ballot compacts survivors into a queue with one atomic reservation
   per surviving warp. Capacity equals the entire batch, so none are dropped.
2. Run a base-2 probable-prime screen on each factor as it is reached.
   This intentionally restricts the search further and can discard otherwise
   valid pseudoprimes with composite factors. Passing this screen is not
   treated as a primality proof.
3. Compare all five CRT signatures, rejecting immediately on a mismatch.
4. Publish one hit after the kernel finishes; the host prints its certificate.

CIOS Montgomery multiplication uses 32-bit limbs, 64-bit multiply-accumulate,
and two guard words. It avoids device `__int128` and preserves the high carry
in final reduction. Context initialization uses exact modular doubling with
overflow correction. A context is reused across bases. Exponentiation uses a
two-bit window and skips leading zero pairs; comparisons and squaring remain
in Montgomery representation.

The sieve and MR kernels are separate so rejected sieve threads do not hold
up expensive MR work. Each launch is bounded, and CUDA API/launch errors are
checked. A hit flag is only contended by actual winners.

The CPU handles scheduling and output, so spawning 28 Python processes would
not help this GPU pipeline. The old infinite Python search is replaced by the
independent result verifier. `miller_rabin_2.cu` includes the main implementation
so both build entry points use identical arithmetic.

## Optional validation and profiling

These commands are provided for your machine and were **not run here**:

```sh
make test_arithmetic
python3 test_arithmetic.py ./test_arithmetic
compute-sanitizer --tool memcheck ./miller_rabin 0 1 4096 128
```

The differential driver checks Montgomery products, exponentiation, and MR
signatures against Python. Vectors cover zero/one exponents, limb boundaries,
near-radix moduli, zero operands, n-1 operands, and randomized 192-bit moduli.
Separate Python checks compare the CRT signature rule against full-modulus MR
for small Chernick products, including composite factors.

For throughput comparisons, keep the starting index and batch size fixed and
try 64, 128, and 256 threads. The emitted candidates/s includes sieve and host
synchronization time. Inspect ptxas register/spill output and profile before
forcing a register limit. The default 128 threads is a starting point, not a
claimed optimum. Measure completed candidate ranges, not only survivor counts.

## References

* [Pomerance, Carmichael Numbers](https://math.dartmouth.edu/~carlp/carmsurvey)
  discusses Chernick's three-factor construction.
* [NVIDIA Ada tuning guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)
  explains occupancy and architecture-specific tuning considerations.

Original repository license: GPL-3.0; see LICENSE.
