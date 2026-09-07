"""Independent verification of GPU output using Python's arbitrary-precision pow."""
import argparse
import json
import math


def signature(n, a, d, s):
    x = pow(a, d, n)
    if x == 1:
        return 0
    for r in range(s):
        if x == n - 1:
            return r + 1
        if x == 1:
            return -1
        x = x * x % n
    return -1


def millar_rabin_test(n, bases):
    """Keep the original public function name; reject non-coprime bases."""
    if n < 3 or n % 2 == 0:
        return n == 2
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    return all(math.gcd(a, n) == 1 and signature(n, a, d, s) >= 0 for a in bases)


def verify(record, bases):
    n, m = int(record["n"], 0), int(record["m"], 0)
    factors = [int(p, 0) for p in record["factors"]]
    if factors != [k * m + 1 for k in (6, 12, 18)]:
        raise ValueError("Factor construction mismatch")
    if m <= 0 or not all(1 < p < n for p in factors) or math.prod(factors) != n:
        raise ValueError("Invalid compositeness certificate")
    if n.bit_length() != 512:
        raise ValueError("Expected exactly 512 bits")
    if record["bases"] != bases or not millar_rabin_test(n, bases):
        raise ValueError("Full-modulus Miller-Rabin verification failed")
    return n, bases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", help="JSON output file from miller_rabin")
    args = parser.parse_args()
    bases = [2, 3, 5, 7, 11]
    with open(args.result, encoding="utf-8") as stream:
        value = verify(json.load(stream), bases)
    print(f"Verified: exactly 512 bits, composite by factorization, passes bases {bases}.")
    print(value)
