// tetris.c — Baremetal Tetris for Tensix BRISC
//
// Runs on the BRISC core (RV32IM @ ~1.35 GHz) with code executing from L1.
// The client drives game speed; this code responds to ticks and updates game state.

#ifndef TETRIS_CORE
#define TETRIS_CORE
#endif
#include "tetris_shared.h"

//////////////////////////////////////////////////////////////// 
// Pieces
//
// Each piece is defined as 4 (x,y) offsets from a pivot point.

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
    // PIECE_I (0) - Cyan
    {{
        {{ {0, 1}, {1, 1}, {2, 1}, {3, 1} }},   // Rotation 0: horizontal
        {{ {2, 0}, {2, 1}, {2, 2}, {2, 3} }},   // Rotation 1: vertical
        {{ {0, 2}, {1, 2}, {2, 2}, {3, 2} }},   // Rotation 2: horizontal (offset)
        {{ {1, 0}, {1, 1}, {1, 2}, {1, 3} }},   // Rotation 3: vertical (offset)
    }},
    // PIECE_O (1) - Yellow
    {{
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},   // All rotations same
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
        {{ {0, 0}, {1, 0}, {0, 1}, {1, 1} }},
    }},
    // PIECE_T (2) - Purple
    {{
        {{ {1, 0}, {0, 1}, {1, 1}, {2, 1} }},   // T pointing up
        {{ {1, 0}, {1, 1}, {2, 1}, {1, 2} }},   // T pointing right
        {{ {0, 1}, {1, 1}, {2, 1}, {1, 2} }},   // T pointing down
        {{ {1, 0}, {0, 1}, {1, 1}, {1, 2} }},   // T pointing left
    }},
    // PIECE_S (3) - Green
    {{
        {{ {1, 0}, {2, 0}, {0, 1}, {1, 1} }},
        {{ {1, 0}, {1, 1}, {2, 1}, {2, 2} }},
        {{ {1, 1}, {2, 1}, {0, 2}, {1, 2} }},
        {{ {0, 0}, {0, 1}, {1, 1}, {1, 2} }},
    }},
    // PIECE_Z (4) - Red
    {{
        {{ {0, 0}, {1, 0}, {1, 1}, {2, 1} }},
        {{ {2, 0}, {1, 1}, {2, 1}, {1, 2} }},
        {{ {0, 1}, {1, 1}, {1, 2}, {2, 2} }},
        {{ {1, 0}, {0, 1}, {1, 1}, {0, 2} }},
    }},
    // PIECE_J (5) - Blue
    {{
        {{ {0, 0}, {0, 1}, {1, 1}, {2, 1} }},
        {{ {1, 0}, {2, 0}, {1, 1}, {1, 2} }},
        {{ {0, 1}, {1, 1}, {2, 1}, {2, 2} }},
        {{ {1, 0}, {1, 1}, {0, 2}, {1, 2} }},
    }},
    // PIECE_L (6) - Orange
    {{
        {{ {2, 0}, {0, 1}, {1, 1}, {2, 1} }},
        {{ {1, 0}, {1, 1}, {1, 2}, {2, 2} }},
        {{ {0, 1}, {1, 1}, {2, 1}, {0, 2} }},
        {{ {0, 0}, {1, 0}, {1, 1}, {1, 2} }},
    }},
};

// Hardware Access

static inline uint32_t read_mcycle(void) {
    uint32_t val;
    __asm__ volatile("csrr %0, mcycle" : "=r"(val));
    return val;
}

static inline void memory_fence(void) {
    __asm__ volatile("fence" ::: "memory");
}

// RNG (xorshift32)

static uint32_t rng_state;

static void rng_init(void) {
    rng_state = read_mcycle();
    if (rng_state == 0) rng_state = 0x12345678;
}

static uint32_t xorshift32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static uint32_t random_piece(void) {
    return xorshift32() % NUM_PIECES;
}

// game state - write copies of game state to shared memory each frame.

static uint8_t board[BOARD_CELLS];
static uint32_t score;
static uint32_t level;
static uint32_t lines_cleared;
static uint32_t cur_piece;
static int32_t cur_x;
static int32_t cur_y;
static uint32_t cur_rot;
static uint32_t next_piece;
static uint32_t gravity_counter;
static uint32_t last_tick;

// gravity delay in ticks per level (index = level - 1, capped at 10)
static const uint32_t GRAVITY_DELAYS[10] = {
    30, 27, 24, 21, 18, 15, 12, 9, 6, 3
};

// board operations

static inline uint8_t board_get(int row, int col) {
    if (row < 0 || row >= BOARD_HEIGHT || col < 0 || col >= BOARD_WIDTH) {
        return 0xFF; // OOB marker
    }
    return board[BOARD_INDEX(row, col)];
}

static inline void board_set(int row, int col, uint8_t val) {
    if (row >= 0 && row < BOARD_HEIGHT && col >= 0 && col < BOARD_WIDTH) {
        board[BOARD_INDEX(row, col)] = val;
    }
}

static void board_clear(void) {
    for (int i = 0; i < BOARD_CELLS; i++) {
        board[i] = CELL_EMPTY;
    }
}

// collisions

static int piece_fits(uint32_t piece, int32_t px, int32_t py, uint32_t rot) {
    const piece_rot_t *pr = &PIECES[piece].rotations[rot & 3];

    for (int i = 0; i < 4; i++) {
        int32_t bx = px + pr->cells[i].x;
        int32_t by = py + pr->cells[i].y;

        // Check bounds
        if (bx < 0 || bx >= BOARD_WIDTH || by >= BOARD_HEIGHT) {
            return 0; // OOB
        }
        // Above top is ok for spawning
        if (by >= 0 && board_get(by, bx) != CELL_EMPTY) {
            return 0; // collision with existing block
        }
    }
    return 1;
}

// piece locking

static void lock_piece(void) {
    const piece_rot_t *pr = &PIECES[cur_piece].rotations[cur_rot & 3];
    uint8_t color = cur_piece + 1;

    for (int i = 0; i < 4; i++) {
        int32_t bx = cur_x + pr->cells[i].x;
        int32_t by = cur_y + pr->cells[i].y;
        board_set(by, bx, color);
    }
}

// line clearing

static int is_line_full(int row) {
    for (int col = 0; col < BOARD_WIDTH; col++) {
        if (board_get(row, col) == CELL_EMPTY) {
            return 0;
        }
    }
    return 1;
}

static void shift_lines_down(int cleared_row) {
    for (int row = cleared_row; row > 0; row--) {
        for (int col = 0; col < BOARD_WIDTH; col++) {
            board[BOARD_INDEX(row, col)] = board[BOARD_INDEX(row - 1, col)];
        }
    }
    // Top row becomes empty
    for (int col = 0; col < BOARD_WIDTH; col++) {
        board[BOARD_INDEX(0, col)] = CELL_EMPTY;
    }
}

static uint32_t clear_lines(void) {
    uint32_t cleared = 0;
    int row = BOARD_HEIGHT - 1;

    while (row >= 0) {
        if (is_line_full(row)) {
            shift_lines_down(row);
            cleared++;
            // Don't decrement row; check same position again after shift
        } else {
            row--;
        }
    }
    return cleared;
}

// score: 100 * level * (lines cleared bonus)
static const uint32_t LINE_SCORES[5] = { 0, 40, 100, 300, 1200 };

static void update_score(uint32_t cleared) {
    if (cleared > 4) cleared = 4;
    score += LINE_SCORES[cleared] * level;
    lines_cleared += cleared;

    // Level up every 10 lines
    uint32_t new_level = (lines_cleared / 10) + 1;
    if (new_level > 10) new_level = 10;
    if (new_level > level) {
        level = new_level;
    }
}

// piece spawning

static int spawn_piece(void) {
    cur_piece = next_piece;
    next_piece = random_piece();
    cur_x = (BOARD_WIDTH - 4) / 2; // Center piece
    cur_y = -1; // Start slightly above top
    cur_rot = 0;

    // Reset gravity counter based on level
    uint32_t lvl_idx = level - 1;
    if (lvl_idx > 9) lvl_idx = 9;
    gravity_counter = GRAVITY_DELAYS[lvl_idx];

    // Check if piece can spawn - game over if not
    if (!piece_fits(cur_piece, cur_x, cur_y, cur_rot)) {
        // Try one row down
        cur_y = 0;
        if (!piece_fits(cur_piece, cur_x, cur_y, cur_rot)) {
            return 0; // Game over
        }
    }
    return 1;
}

// movement and rotation

static int try_move(int32_t dx, int32_t dy) {
    if (piece_fits(cur_piece, cur_x + dx, cur_y + dy, cur_rot)) {
        cur_x += dx;
        cur_y += dy;
        return 1;
    }
    return 0;
}

static int try_rotate(void) {
    uint32_t new_rot = (cur_rot + 1) & 3;

    // Try normal rotation
    if (piece_fits(cur_piece, cur_x, cur_y, new_rot)) {
        cur_rot = new_rot;
        return 1;
    }

    // Wall kick: try shifting left/right
    if (piece_fits(cur_piece, cur_x - 1, cur_y, new_rot)) {
        cur_x -= 1;
        cur_rot = new_rot;
        return 1;
    }
    if (piece_fits(cur_piece, cur_x + 1, cur_y, new_rot)) {
        cur_x += 1;
        cur_rot = new_rot;
        return 1;
    }

    // For I piece, try 2 cells
    if (cur_piece == PIECE_I) {
        if (piece_fits(cur_piece, cur_x - 2, cur_y, new_rot)) {
            cur_x -= 2;
            cur_rot = new_rot;
            return 1;
        }
        if (piece_fits(cur_piece, cur_x + 2, cur_y, new_rot)) {
            cur_x += 2;
            cur_rot = new_rot;
            return 1;
        }
    }

    return 0; // Rotation failed
}

static void hard_drop(void) {
    while (try_move(0, 1)) {
        // Keep moving down
    }
}

// shared memory IO

static void write_state_to_shared(void) {
    volatile tetris_ctrl_t *ctrl = CTRL_PTR;
    volatile uint8_t *shared_board = BOARD_PTR;

    // Copy board to shared memory
    for (int i = 0; i < BOARD_CELLS; i++) {
        shared_board[i] = board[i];
    }

    // Write control block (write ACK last)
    ctrl->score = score;
    ctrl->level = level;
    ctrl->lines = lines_cleared;
    ctrl->cur_piece = cur_piece;
    ctrl->cur_x = cur_x;
    ctrl->cur_y = cur_y;
    ctrl->cur_rot = cur_rot;
    ctrl->next_piece = next_piece;

    memory_fence();
}

// initialize game

static void game_init(void) {
    volatile tetris_ctrl_t *ctrl = CTRL_PTR;

    // Initialize RNG from hardware cycle counter
    rng_init();

    // Clear board
    board_clear();

    // Initialize game state
    score = 0;
    level = 1;
    lines_cleared = 0;
    last_tick = 0;

    // Generate first two pieces
    next_piece = random_piece();
    spawn_piece();

    // Write initial state
    write_state_to_shared();

    // Signal we're ready
    ctrl->game_status = STATUS_RUNNING;
    memory_fence();
}

// step one game tick

static int process_tick(uint32_t input_keys) {
    int piece_locked = 0;

    // Process input
    if (input_keys & INPUT_LEFT) {
        try_move(-1, 0);
    }
    if (input_keys & INPUT_RIGHT) {
        try_move(1, 0);
    }
    if (input_keys & INPUT_DOWN) {
        if (!try_move(0, 1)) {
            piece_locked = 1;
        }
    }
    if (input_keys & INPUT_ROTATE) {
        try_rotate();
    }
    if (input_keys & INPUT_HARD_DROP) {
        hard_drop();
        piece_locked = 1;
    }

    // Gravity
    if (!piece_locked) {
        gravity_counter--;
        if (gravity_counter == 0) {
            if (!try_move(0, 1)) {
                piece_locked = 1;
            }
            // Reset gravity counter
            uint32_t lvl_idx = level - 1;
            if (lvl_idx > 9) lvl_idx = 9;
            gravity_counter = GRAVITY_DELAYS[lvl_idx];
        }
    }

    // Lock piece if it can't move down
    if (piece_locked) {
        lock_piece();

        // Check for line clears
        uint32_t cleared = clear_lines();
        if (cleared > 0) {
            update_score(cleared);
        }

        // Spawn next piece
        if (!spawn_piece()) {
            return 0; // Game over
        }
    }

    return 1; // Game continues
}

// --------------------------------------------------------------------------
// Main Game Loop
// --------------------------------------------------------------------------

int main(void) {
    volatile tetris_ctrl_t *ctrl = CTRL_PTR;

    // Initialize the game
    game_init();

    // Main loop: wait for host tick, process, ack
    while (1) {
        // Wait for new tick from host
        uint32_t host_tick;
        do {
            host_tick = ctrl->host_tick;
        } while (host_tick == last_tick);

        last_tick = host_tick;

        // Read and clear input
        uint32_t keys = ctrl->input_keys;
        ctrl->input_keys = 0;
        memory_fence();

        // Process game logic
        int alive = process_tick(keys);

        // Update shared memory with new state
        write_state_to_shared();

        if (!alive) {
            ctrl->game_status = STATUS_GAME_OVER;
            memory_fence();
            ctrl->core_ack = host_tick;
            break;
        }

        // Ack this tick
        ctrl->core_ack = host_tick;
        memory_fence();
    }

    // Game over - spin forever
    while (1) {
        __asm__ volatile("" ::: "memory");
    }

    return 0;
}
