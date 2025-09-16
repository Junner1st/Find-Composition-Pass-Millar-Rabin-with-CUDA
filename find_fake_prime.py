from Crypto.Util.number import getPrime, size, GCD, isPrime
from Crypto.Random.random import randrange
from concurrent.futures import ProcessPoolExecutor, as_completed

SIZE = 512

def millar_rabin_test(n, bases):
    def is_strong_pseudoprime(n, a):
        if n < 2:
            return False
        # write n-1 = 2^s * d with d odd
        d = n - 1
        s = 0
        while d % 2 == 0:
            d //= 2
            s += 1
        x = pow(a, d, n)
        if x == 1 or x == n-1:
            return True
        for _ in range(s-1):
            x = (x * x) % n
            if x == n-1:
                return True
        return False

    for a in bases:
        if GCD(a, n) != 1:
            return False
        if not is_strong_pseudoprime(n, a):
            return False
    return True

def construct_smooth_p_worker(bases: list) -> int:
    while True:
        p = 2
        while size(p) < SIZE:
            p *= getPrime(randrange(3, 12))
        if millar_rabin_test(p, bases):
            return p

def construct_smooth_p_parallel(bases: list, workers: int = 25) -> int:
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(construct_smooth_p_worker, bases) for _ in range(workers)]
        for future in as_completed(futures):
            result = future.result()
            # Cancel other futures
            for f in futures:
                f.cancel()
            return result

if __name__=="__main__":
    bases = [2, 3, 5, 7]
    print(construct_smooth_p_parallel(bases, workers=28))


#### This gonna take forever ####
