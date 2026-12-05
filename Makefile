CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
AVX512  ?= -O3 -mavx512f -mavx512bw -mavx512vnni
LDLIBS  ?= -lm

xp_d128: xp_d128_gqa.c xp512_d128.c xp512_d128.h
	$(CC) $(CFLAGS) -c xp_d128_gqa.c -o xp_d128_gqa.o
	$(CC) $(AVX512) -c xp512_d128.c -o xp512_d128.o
	$(CC) -fopenmp xp_d128_gqa.o xp512_d128.o -o $@ $(LDLIBS)

.PHONY: run clean
run: xp_d128
	./xp_d128

clean:
	rm -f *.o xp_d128 xp_d128.exe
