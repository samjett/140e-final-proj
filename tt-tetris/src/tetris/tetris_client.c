// tetris_client.c - rendering tetris reading state from Tenstorrent Blackhole BRISC
//
// Loads the Tetris binary onto BRISC, steps the game loop from host machine,
// renders to terminal with ANSI colors, and handles keyboard input.
//
// Build:  make tetris_client
// Run:    sudo ./tetris_client src/tetris/tetris.bin [device_path]
//

#include "../common/bh_device.h"
#include "tetris_shared.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#define FATAL(fmt, ...) do { \
    fprintf(stderr, "FATAL: " fmt " (%s:%d)\n", ##__VA_ARGS__, __FILE__, __LINE__); \
    exit(1); \
} while (0)

// Frame rate target: ~30 fps = 33ms per frame
#define FRAME_US  33000

// Tile coordinates for Tensix
#define TILE_X  1
#define TILE_Y  2

// --------------------------------------------------------------------------
// Piece definitions (mirror of core-side definitions for rendering)
// --------------------------------------------------------------------------

typedef struct {
    int8_t x, y;
} offset_t;

typedef struct {
    offset_t cells[4];
} piece_rot_t;

typedef struct {
    piece_rot_t rotations[NUM_ROTATIONS];
} piece_def_t;

static const piece_def_t PIECES[NUM_PIECES] = {
    // PIECE_I (0)
    {{
        {{ {0, 1}, {1, 1}, {2, 1}, {3, 1} }},
        {{ {2, 0}, {2, 1}, {2, 2}, {2, 3} }},
        {{ {0, 2}, {1, 2}, {2, 2}, {3, 2} }},
        {{ {1, 0}, {1, 1}, {1, 2}, {1, 3} }},
    }},
    // PIECE_O (1)
    {{
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
    }},
    // PIECE_T (2)
    {{
        {{ {1, 0}, {0, 1}, {1, 1}, {2, 1} }},
        {{ {1, 0}, {1, 1}, {2, 1}, {1, 2} }},
        {{ {0, 1}, {1, 1}, {2, 1}, {1, 2} }},
        {{ {1, 0}, {0, 1}, {1, 1}, {1, 2} }},
    }},
    // PIECE_S (3)
    {{
        {{ {1, 0}, {2, 0}, {0, 1}, {1, 1} }},
        {{ {1, 0}, {1, 1}, {2, 1}, {2, 2} }},
        {{ {1, 1}, {2, 1}, {0, 2}, {1, 2} }},
        {{ {0, 0}, {0, 1}, {1, 1}, {1, 2} }},
    }},
    // PIECE_Z (4)
    {{
        {{ {0, 0}, {1, 0}, {1, 1}, {2, 1} }},
        {{ {2, 0}, {1, 1}, {2, 1}, {1, 2} }},
        {{ {0, 1}, {1, 1}, {1, 2}, {2, 2} }},
        {{ {1, 0}, {0, 1}, {1, 1}, {0, 2} }},
    }},
    // PIECE_J (5)
    {{
        {{ {0, 0}, {0, 1}, {1, 1}, {2, 1} }},
        {{ {1, 0}, {2, 0}, {1, 1}, {1, 2} }},
        {{ {0, 1}, {1, 1}, {2, 1}, {2, 2} }},
        {{ {1, 0}, {1, 1}, {0, 2}, {1, 2} }},
    }},
    // PIECE_L (6)
    {{
        {{ {2, 0}, {0, 1}, {1, 1}, {2, 1} }},
        {{ {1, 0}, {1, 1}, {1, 2}, {2, 2} }},
        {{ {0, 1}, {1, 1}, {2, 1}, {0, 2} }},
        {{ {0, 0}, {1, 0}, {1, 1}, {1, 2} }},
    }},
};

// ANSI 256-color codes for pieces (index = piece_type + 1, 0 = empty)
static const int PIECE_COLORS[8] = {
    0,    // 0: empty (not used for block)
    14,   // 1: I - cyan
    11,   // 2: O - yellow
    13,   // 3: T - magenta/purple
    10,   // 4: S - green
    9,    // 5: Z - red
    12,   // 6: J - blue
    208,  // 7: L - orange
};

// --------------------------------------------------------------------------
// Terminal handling
// --------------------------------------------------------------------------

static struct termios orig_termios;
static int terminal_raw = 0;
static bh_device_t *g_dev = NULL;

static void terminal_restore(void) {
    if (terminal_raw) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_termios);
        terminal_raw = 0;
    }
    // Show cursor
    printf("\033[?25h");
    fflush(stdout);
}

static void terminal_raw_mode(void) {
    if (tcgetattr(STDIN_FILENO, &orig_termios) < 0) {
        FATAL("tcgetattr failed");
    }

    struct termios raw = orig_termios;
    raw.c_lflag &= ~(ECHO | ICANON);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;

    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) < 0) {
        FATAL("tcsetattr failed");
    }

    // Make stdin non-blocking
    int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK);

    terminal_raw = 1;

    // Hide cursor
    printf("\033[?25l");
    fflush(stdout);
}

static void signal_handler(int sig) {
    (void)sig;
    if (g_dev) {
        bh_tlb_write_u32(g_dev, SOFT_RESET_ADDR, SOFT_RESET_ALL_RISCV);
    }
    terminal_restore();
    printf("\nInterrupted. BRISC stopped.\n");
    exit(0);
}

// --------------------------------------------------------------------------
// Keyboard input
// --------------------------------------------------------------------------

static uint32_t poll_keyboard(void) {
    uint32_t keys = 0;
    char c;

    while (read(STDIN_FILENO, &c, 1) == 1) {
        switch (c) {
            case 'a':
            case 'A':
                keys |= INPUT_LEFT;
                break;
            case 'd':
            case 'D':
                keys |= INPUT_RIGHT;
                break;
            case 's':
            case 'S':
                keys |= INPUT_DOWN;
                break;
            case 'w':
            case 'W':
                keys |= INPUT_ROTATE;
                break;
            case ' ':
                keys |= INPUT_HARD_DROP;
                break;
            case 'q':
            case 'Q':
                return 0xFFFFFFFF;  // Signal quit
            case '\033':  // ESC or escape sequence (arrow keys)
                // Check if this is an escape sequence or just ESC
                if (read(STDIN_FILENO, &c, 1) != 1) {
                    return 0xFFFFFFFF;  // Plain ESC - quit
                }
                if (c != '[') {
                    // Not an escape sequence, treat as quit
                    return 0xFFFFFFFF;
                }
                // Arrow key sequence
                if (read(STDIN_FILENO, &c, 1) == 1) {
                    switch (c) {
                        case 'A': keys |= INPUT_ROTATE; break;     // Up
                        case 'B': keys |= INPUT_DOWN; break;       // Down
                        case 'C': keys |= INPUT_RIGHT; break;      // Right
                        case 'D': keys |= INPUT_LEFT; break;       // Left
                    }
                }
                break;
        }
    }

    return keys;
}

// --------------------------------------------------------------------------
// Terminal rendering
// --------------------------------------------------------------------------

static void render_block(int color) {
    if (color == 0) {
        printf("\033[48;5;236m  \033[0m");  // Dark gray for empty
    } else {
        printf("\033[48;5;%dm  \033[0m", PIECE_COLORS[color]);
    }
}

static void render_game(uint8_t *board, tetris_ctrl_t *ctrl) {
    // Build display buffer with current piece overlaid
    uint8_t display[BOARD_CELLS];
    memcpy(display, board, BOARD_CELLS);

    // Overlay current piece
    if (ctrl->cur_piece < NUM_PIECES) {
        const piece_rot_t *pr = &PIECES[ctrl->cur_piece].rotations[ctrl->cur_rot & 3];
        uint8_t color = ctrl->cur_piece + 1;

        for (int i = 0; i < 4; i++) {
            int bx = ctrl->cur_x + pr->cells[i].x;
            int by = ctrl->cur_y + pr->cells[i].y;

            if (bx >= 0 && bx < BOARD_WIDTH && by >= 0 && by < BOARD_HEIGHT) {
                display[BOARD_INDEX(by, bx)] = color;
            }
        }
    }

    // Move cursor to home position
    printf("\033[H");

    // Title
    printf("\033[1;36m   TETRIS on BRISC\033[0m\n\n");

    // Render board with border
    printf("  ");
    for (int col = 0; col < BOARD_WIDTH; col++) {
        printf("\033[48;5;240m  \033[0m");
    }
    printf("\n");

    for (int row = 0; row < BOARD_HEIGHT; row++) {
        printf("  ");
        for (int col = 0; col < BOARD_WIDTH; col++) {
            render_block(display[BOARD_INDEX(row, col)]);
        }

        // Side panel info
        if (row == 1) {
            printf("    \033[1mSCORE:\033[0m %u", ctrl->score);
        } else if (row == 3) {
            printf("    \033[1mLEVEL:\033[0m %u", ctrl->level);
        } else if (row == 5) {
            printf("    \033[1mLINES:\033[0m %u", ctrl->lines);
        } else if (row == 8) {
            printf("    \033[1mNEXT:\033[0m");
        } else if (row >= 10 && row <= 13 && ctrl->next_piece < NUM_PIECES) {
            // Render next piece preview (4x4 area)
            printf("    ");
            const piece_rot_t *pr = &PIECES[ctrl->next_piece].rotations[0];
            int preview_row = row - 10;
            for (int preview_col = 0; preview_col < 4; preview_col++) {
                int found = 0;
                for (int i = 0; i < 4; i++) {
                    if (pr->cells[i].x == preview_col && pr->cells[i].y == preview_row) {
                        render_block(ctrl->next_piece + 1);
                        found = 1;
                        break;
                    }
                }
                if (!found) {
                    printf("  ");  // Empty space in preview
                }
            }
        } else if (row == 16) {
            printf("    \033[2mControls:\033[0m");
        } else if (row == 17) {
            printf("    \033[2mA/D or \xe2\x86\x90/\xe2\x86\x92 : Move\033[0m");
        } else if (row == 18) {
            printf("    \033[2mW or \xe2\x86\x91 : Rotate\033[0m");
        } else if (row == 19) {
            printf("    \033[2mSpace : Hard drop\033[0m");
        }

        printf("\033[K\n");  // Clear to end of line
    }

    // Bottom border
    printf("  ");
    for (int col = 0; col < BOARD_WIDTH; col++) {
        printf("\033[48;5;240m  \033[0m");
    }
    printf("\n");

    printf("\n  \033[2mPress Q or ESC to quit\033[0m\033[K\n");

    fflush(stdout);
}

static void render_game_over(tetris_ctrl_t *ctrl) {
    printf("\033[H\033[2J");  // Clear screen
    printf("\n\n");
    printf("  \033[1;31m   GAME OVER!\033[0m\n\n");
    printf("  Final Score: %u\n", ctrl->score);
    printf("  Level:       %u\n", ctrl->level);
    printf("  Lines:       %u\n", ctrl->lines);
    printf("\n");
    fflush(stdout);
}

// --------------------------------------------------------------------------
// Kernel loading
// --------------------------------------------------------------------------

static int load_kernel(const char *path, void *buf, size_t buf_size, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (sz < 0 || (size_t)sz > buf_size) {
        fclose(f);
        return -1;
    }

    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    *out_size = n;
    return 0;
}

// --------------------------------------------------------------------------
// Main
// --------------------------------------------------------------------------

int main(int argc, char **argv) {
    const char *dev_path = "/dev/tenstorrent/0";
    const char *kernel_path = NULL;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <tetris.bin> [device_path]\n", argv[0]);
        fprintf(stderr, "  tetris.bin: path to compiled Tetris binary for BRISC\n");
        fprintf(stderr, "  device_path: Tenstorrent device (default: /dev/tenstorrent/0)\n");
        return 1;
    }

    kernel_path = argv[1];
    if (argc > 2) {
        dev_path = argv[2];
    }

    printf("=== Tetris on Baby RISC-V ===\n");
    printf("Kernel: %s\n", kernel_path);
    printf("Device: %s\n", dev_path);
    printf("Target: tile (%u,%u)\n\n", TILE_X, TILE_Y);

    // Open device
    bh_device_t *dev = bh_device_open(dev_path);
    if (!dev) {
        FATAL("Could not open '%s'", dev_path);
    }
    g_dev = dev;
    printf("[1/6] Device opened, TLB allocated\n");

    // Set TLB to target tile
    bh_set_tlb_xy(dev, TILE_X, TILE_Y);
    printf("[2/6] TLB targeting tile (%u,%u)\n", TILE_X, TILE_Y);

    // Hold all RISCV cores in reset
    bh_tlb_write_u32(dev, SOFT_RESET_ADDR, SOFT_RESET_ALL_RISCV);
    printf("[3/6] All RISCV cores held in reset\n");

    // Load kernel binary
    char kernel_buf[32768];  // 32 KiB max
    size_t kernel_sz;
    if (load_kernel(kernel_path, kernel_buf, sizeof(kernel_buf), &kernel_sz) != 0) {
        FATAL("Could not load kernel from '%s'", kernel_path);
    }
    printf("[4/6] Loaded %zu bytes from %s\n", kernel_sz, kernel_path);

    // Copy kernel to L1 at address 0x0
    memcpy(bh_set_tlb_addr(dev, TETRIS_CODE_BASE), kernel_buf, kernel_sz);

    // Zero the control block and board area
    memset(bh_set_tlb_addr(dev, TETRIS_CTRL_BASE), 0, TETRIS_CTRL_SIZE + TETRIS_BOARD_SIZE);

    // Setup NOC cleanup (auto-reset on process exit)
    {
        struct tenstorrent_set_noc_cleanup req;
        memset(&req, 0, sizeof(req));
        req.argsz   = sizeof(req);
        req.enabled = 1;
        req.x       = (dev->tlb_cfg[1] >> 11) & 0x3f;
        req.y       = (dev->tlb_cfg[1] >> 17) & 0x3f;
        req.addr    = SOFT_RESET_ADDR;
        req.data    = SOFT_RESET_ALL_RISCV;
        if (ioctl(dev->fd, TENSTORRENT_IOCTL_SET_NOC_CLEANUP, &req) < 0) {
            fprintf(stderr, "  Warning: SET_NOC_CLEANUP failed\n");
        }
    }

    // Release BRISC from reset
    bh_tlb_write_u32(dev, SOFT_RESET_ADDR, SOFT_RESET_ALL_RISCV & ~SOFT_RESET_BRISC);
    printf("[5/6] BRISC released - waiting for game initialization...\n");

    // Wait for game to be ready (STATUS_RUNNING)
    uint64_t t0 = bh_host_nanos();
    uint64_t timeout_ns = 2000000000ull;  // 2 sec
    uint32_t status = STATUS_INITIALIZING;

    while ((bh_host_nanos() - t0) < timeout_ns) {
        status = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_GAME_STATUS);
        if (status == STATUS_RUNNING) break;
        usleep(1000);
    }

    if (status != STATUS_RUNNING) {
        bh_tlb_write_u32(dev, SOFT_RESET_ADDR, SOFT_RESET_ALL_RISCV);
        FATAL("Game failed to initialize (status = 0x%X)", status);
    }
    printf("[6/6] Game running!\n\n");

    // Set up terminal and signal handlers
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    atexit(terminal_restore);
    terminal_raw_mode();

    // Clear screen
    printf("\033[2J");

    // Game loop state
    uint8_t board[BOARD_CELLS];
    tetris_ctrl_t ctrl;
    uint32_t tick = 0;

    // Main game loop
    while (1) {
        // Read game state from L1
        status = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_GAME_STATUS);
        if (status == STATUS_GAME_OVER) {
            // Read final state
            ctrl.score = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_SCORE);
            ctrl.level = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_LEVEL);
            ctrl.lines = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_LINES);
            render_game_over(&ctrl);
            break;
        }

        // Read board (200 bytes)
        memcpy(board, bh_set_tlb_addr(dev, TETRIS_BOARD_BASE), BOARD_CELLS);

        // Read control block
        ctrl.score = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_SCORE);
        ctrl.level = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_LEVEL);
        ctrl.lines = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_LINES);
        ctrl.cur_piece = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_CUR_PIECE);
        ctrl.cur_x = (int32_t)bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_CUR_X);
        ctrl.cur_y = (int32_t)bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_CUR_Y);
        ctrl.cur_rot = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_CUR_ROT);
        ctrl.next_piece = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_NEXT_PIECE);

        // Render to terminal
        render_game(board, &ctrl);

        // Read keyboard input
        uint32_t keys = poll_keyboard();
        if (keys == 0xFFFFFFFF) {
            break;  // User quit
        }

        // Write input keys to L1
        bh_tlb_write_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_INPUT_KEYS, keys);

        // Increment tick
        tick++;
        bh_tlb_write_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_HOST_TICK, tick);

        // Wait for core to acknowledge (with timeout)
        t0 = bh_host_nanos();
        timeout_ns = 100000000ull;  // 100ms timeout per frame
        uint32_t ack;

        while ((bh_host_nanos() - t0) < timeout_ns) {
            ack = bh_tlb_read_u32(dev, TETRIS_CTRL_BASE + CTRL_OFF_CORE_ACK);
            if (ack == tick) break;
        }

        if (ack != tick) {
            fprintf(stderr, "\nWarning: Core did not ack tick %u (ack=%u)\n", tick, ack);
        }

        // Frame pacing
        usleep(FRAME_US);
    }

    // Stop BRISC
    bh_tlb_write_u32(dev, SOFT_RESET_ADDR, SOFT_RESET_ALL_RISCV);
    printf("\nBRISC reset, gg\n");

    bh_device_close(dev);
    return 0;
}
