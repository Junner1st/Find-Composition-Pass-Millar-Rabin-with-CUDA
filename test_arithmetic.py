"""Run explicitly on the target machine; compare device arithmetic with Python."""
import argparse
import random
import subprocess
from find_fake_prime import signature, millar_rabin_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", nargs="?", default="./test_arithmetic")
    args = parser.parse_args()
    rng = random.Random(4090)
    rows = []
    moduli = [13, 17, 97, 561, 2047, 3215031751]
    moduli += [(1 << k) + delta for k in (32, 64, 128, 170, 171, 191)
               for delta in (-1, 1, 3)]
    moduli += [(1 << 192) - 1, (1 << 192) - 17]
    moduli += [rng.getrandbits(192) | (1 << 191) | 1 for _ in range(128)]
    for n in moduli:
        nm1 = n - 1
        s = (nm1 & -nm1).bit_length() - 1
        for a, b in ((0, 0), (1, n - 1), (n - 1, n - 1),
                     (rng.randrange(n), rng.randrange(n))):
            for e in (0, 1, nm1 >> s, rng.getrandbits(512) | 1):
                rows.append((n, a, b, e, rng.choice([2, 3, 5, 7, 11]), s))
    data = str(len(rows)) + "\n"
    data += "".join(f"{n:x} {a:x} {b:x} {e:x} {base} {s}\n"
                    for n, a, b, e, base, s in rows)
    run = subprocess.run([args.driver], input=data, text=True, capture_output=True, check=True)
    lines = run.stdout.splitlines()
    if len(lines) != len(rows):
        raise AssertionError("Driver returned the wrong number of rows")
    for i, ((n, a, b, e, base, s), line) in enumerate(zip(rows, lines)):
        mul, power, sig = line.split()
        actual = (int(mul, 16), int(power, 16), int(sig))
        expected = (a * b % n, pow(base, e, n), signature(n, base, e, s))
        if actual != expected:
            raise AssertionError(f"Mismatch at vector {i}: {actual} != {expected}")
    # Check the CRT signature rule against full-modulus MR on small constructions,
    # including factors that are composite and without the search's prime screen.
    for m in range(1, 1000):
        factors = [6 * m + 1, 12 * m + 1, 18 * m + 1]
        n = factors[0] * factors[1] * factors[2]
        d = n - 1
        s = (d & -d).bit_length() - 1
        d >>= s
        for base in (2, 3, 5, 7, 11):
            sigs = [signature(p, base, d, s) for p in factors]
            crt = sigs[0] >= 0 and len(set(sigs)) == 1
            if crt != millar_rabin_test(n, [base]):
                raise AssertionError(f"CRT mismatch: m={m}, base={base}")
    print(f"Passed {len(rows)} device vectors and 4995 CRT checks.")


if __name__ == "__main__":
    main()
