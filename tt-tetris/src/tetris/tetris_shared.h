// Tetris shared definitions — included by both BRISC core code and client code.
// Defines memory layout, control block structure, and game constants.
// note when you read "host" this refers to the host machine for the card, 
// which is functionally the cleint of the tetris game.

#ifndef TETRIS_SHARED_H
#define TETRIS_SHARED_H

#include <stdint.h>

// --------------------------------------------------------------------------
// L1 Memory Layout (1536 KiB total = 0x000000 -- 0x17FFFF)
// --------------------------------------------------------------------------

#define TETRIS_CODE_BASE   0x000000   // .text + .rodata (32 KiB) 
#define TETRIS_CODE_SIZE   0x008000

#define TETRIS_DATA_BASE   0x008000   // .data + .bss (32 KiB) 
#define TETRIS_DATA_SIZE   0x008000

#define TETRIS_CTRL_BASE   0x010000   // control block (256 bytes) 
#define TETRIS_CTRL_SIZE   0x000100

#define TETRIS_BOARD_BASE  0x010100   // board state (256 bytes, 200 used) 
#define TETRIS_BOARD_SIZE  0x000100

// stack lives in local data RAM, not L1. SP starts at top of 8 KiB region. 
#define TETRIS_STACK_BASE  0xFFB00000
#define TETRIS_STACK_SIZE  0x00002000  // 8 KiB 
#define TETRIS_STACK_TOP   (TETRIS_STACK_BASE + TETRIS_STACK_SIZE)

// control block offsets (at TETRIS_CTRL_BASE)
#define CTRL_OFF_HOST_TICK   0x00   // Host->Core: frame counter 
#define CTRL_OFF_CORE_ACK    0x04   // Core->Host: ack = host_tick when done 
#define CTRL_OFF_INPUT_KEYS  0x08   // Host->Core: input bitmask 
#define CTRL_OFF_GAME_STATUS 0x0C   // Core->Host: game state 
#define CTRL_OFF_SCORE       0x10   // Core->Host: current score 
#define CTRL_OFF_LEVEL       0x14   // Core->Host: current level (1-based) 
#define CTRL_OFF_LINES       0x18   // Core->Host: total lines cleared 
#define CTRL_OFF_CUR_PIECE   0x1C   // Core->Host: current piece type (0-6) 
#define CTRL_OFF_CUR_X       0x20   // Core->Host: piece X (signed, column) 
#define CTRL_OFF_CUR_Y       0x24   // Core->Host: piece Y (signed, row) 
#define CTRL_OFF_CUR_ROT     0x28   // Core->Host: rotation (0-3) 
#define CTRL_OFF_NEXT_PIECE  0x2C   // Core->Host: next piece type 

// input key bitmask (written to CTRL_OFF_INPUT_KEYS) 
#define INPUT_LEFT       (1u << 0)
#define INPUT_RIGHT      (1u << 1)
#define INPUT_DOWN       (1u << 2)   // Soft drop 
#define INPUT_ROTATE     (1u << 3)
#define INPUT_HARD_DROP  (1u << 4)

#define STATUS_INITIALIZING  0
#define STATUS_RUNNING       1
#define STATUS_GAME_OVER     2
#define STATUS_EXIT          0xDEAD

// tetris game constants
#define BOARD_WIDTH   10
#define BOARD_HEIGHT  20
#define BOARD_CELLS   (BOARD_WIDTH * BOARD_HEIGHT)  // 200 bytes 

#define NUM_PIECES    7   // I, O, T, S, Z, J, L 
#define NUM_ROTATIONS 4

// control block structure - mirrors the memory layout at TETRIS_CTRL_BASE.
// use volatile pointers when accessing from either side.

typedef struct tetris_ctrl {
    uint32_t host_tick;     // +0x00: Host increments each frame 
    uint32_t core_ack;      // +0x04: Core writes = host_tick when done 
    uint32_t input_keys;    // +0x08: Bitmask of pressed keys 
    uint32_t game_status;   // +0x0C: STATUS_* values 
    uint32_t score;         // +0x10: Current score 
    uint32_t level;         // +0x14: Current level (1-based) 
    uint32_t lines;         // +0x18: Total lines cleared 
    uint32_t cur_piece;     // +0x1C: Current piece type (0-6) 
    int32_t  cur_x;         // +0x20: Piece X position (column, signed) 
    int32_t  cur_y;         // +0x24: Piece Y position (row from top, signed) 
    uint32_t cur_rot;       // +0x28: Rotation state (0-3) 
    uint32_t next_piece;    // +0x2C: Next piece type 
} tetris_ctrl_t;

// piece types

#define PIECE_I  0
#define PIECE_O  1
#define PIECE_T  2
#define PIECE_S  3
#define PIECE_Z  4
#define PIECE_J  5
#define PIECE_L  6

// cell values in board array: 0 = empty, 1-7 = piece color (matches piece type + 1) 
#define CELL_EMPTY  0

// helper macros for board access (row-major, row 0 = top) 

#define BOARD_INDEX(row, col)  ((row) * BOARD_WIDTH + (col))

// pointer macros for core code (direct L1 access) 
// use these in the BRISC core code to access shared memory.
// all pointers are volatile to prevent compiler reordering.

#ifdef TETRIS_CORE
#define CTRL_PTR   ((volatile tetris_ctrl_t *)TETRIS_CTRL_BASE)
#define BOARD_PTR  ((volatile uint8_t *)TETRIS_BOARD_BASE)
#endif

#endif // TETRIS_SHARED_H
