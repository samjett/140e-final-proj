/*
 * Tetris linker script for BRISC (RV32IM)
 *
 * Memory layout:
 *   0x000000 -- 0x007FFF : Code (.text + .rodata)  32 KiB
 *   0x008000 -- 0x00FFFF : Data (.data + .bss)     32 KiB
 *   0x010000+            : Control/board (shared with host, not linked)
 *
 * BRISC resets to PC=0x0, so code must start there.
 * Stack is in local data RAM at 0xFFB00000 (8 KiB), set by crt0.s.
 *
 * Note: riscv64-unknown-elf-ld does not accept // in .lds files; use block comments only.
 */

ENTRY(_start)

MEMORY
{
    CODE (rx)  : ORIGIN = 0x000000, LENGTH = 32K
    DATA (rw)  : ORIGIN = 0x008000, LENGTH = 32K
}

SECTIONS
{
    /* Code section at L1 base (BRISC reset PC) */
    .text : {
        *(.text.startup)   /* crt0 _start comes first */
        *(.text .text.*)
        *(.rodata .rodata.*)
        . = ALIGN(4);
    } > CODE

    /* Initialized data */
    .data : {
        *(.data .data.*)
        . = ALIGN(4);
    } > DATA

    /* Uninitialized data (zeroed by crt0) */
    .bss : {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > DATA

    /* Symbols for crt0 */
    _end = .;
}
