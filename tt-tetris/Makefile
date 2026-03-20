# Tetris for Tensix BRISC
# make          - build client + firmware
# make hw-tetris [DEV=/dev/tenstorrent/0] - run on device

CC         = gcc
CFLAGS     = -O2 -Wall -I src
RISCV_GCC  = $(shell which riscv32-unknown-elf-gcc 2>/dev/null || echo riscv64-unknown-elf-gcc)
OBJCOPY    = $(subst gcc,objcopy,$(RISCV_GCC))
RV_CFLAGS  = -march=rv32im -mabi=ilp32 -O2 -nostdlib -nostartfiles -ffreestanding -DTETRIS_CORE
DEV       ?= /dev/tenstorrent/0

.PHONY: all hw-tetris clean

all: tetris_client src/tetris/tetris.bin

src/tetris/tetris.bin: src/tetris/tetris.elf
	$(OBJCOPY) -O binary $< $@

src/tetris/tetris.elf: src/tetris/startup.s src/tetris/tetris.c src/tetris/tetris.lds src/tetris/tetris_shared.h
	$(RISCV_GCC) $(RV_CFLAGS) -I src/tetris -T src/tetris/tetris.lds -o $@ src/tetris/startup.s src/tetris/tetris.c

tetris_client: src/tetris/tetris_client.c src/common/bh_device.o src/tetris/tetris_shared.h
	$(CC) $(CFLAGS) -I src/tetris -o $@ src/tetris/tetris_client.c src/common/bh_device.o

src/common/bh_device.o: src/common/bh_device.c src/common/bh_device.h
	$(CC) $(CFLAGS) -c -o $@ $<

hw-tetris: tetris_client src/tetris/tetris.bin
	sudo ./tetris_client src/tetris/tetris.bin $(DEV)

clean:
	rm -f tetris_client src/common/bh_device.o src/tetris/tetris.elf src/tetris/tetris.bin
