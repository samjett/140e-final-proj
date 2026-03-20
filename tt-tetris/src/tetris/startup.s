# startup.s — BRISC startup for Tetris 
# RV32IM instruction set
# tasks:
#   1. Set stack pointer to top of local data RAM (0xFFB02000)
#   2. Zero the BSS section
#   3. Call main()
#   4. Halt on return (infinite loop)
#
# Build: riscv32-unknown-elf-gcc -march=rv32im -mabi=ilp32 -nostdlib -nostartfiles \
#        -ffreestanding -T tetris.lds -o tetris.elf crt0.s tetris.c

.section .text.startup, "ax", @progbits
.global _start
.type _start, @function

_start:
    # 1. Set stack pointer to top of 8 KiB local data RAM
    #    SP = 0xFFB00000 + 0x2000 = 0xFFB02000
    lui     sp, 0xFFB02       # sp = 0xFFB02000 (upper 20 bits)
    # Lower 12 bits are 0, so no addi needed

    # 2. Zero BSS section
    #    Loop from __bss_start to __bss_end, storing zeros
    la      a0, __bss_start
    la      a1, __bss_end
    j       .Lbss_check

.Lbss_zero:
    sw      zero, 0(a0)
    addi    a0, a0, 4

.Lbss_check:
    bltu    a0, a1, .Lbss_zero

    # 3. Call main()
    #    C signature: int main(void)
    call    main

    # 4. Halt — main should never return, but if it does, spin forever
.Lhalt:
    j       .Lhalt

.size _start, . - _start
