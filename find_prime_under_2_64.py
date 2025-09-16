from gmpy2 import prev_prime
base=2<<64
for _ in range(100):
    base=prev_prime(base)
    print(end=f"{prev_prime(base)} ")

