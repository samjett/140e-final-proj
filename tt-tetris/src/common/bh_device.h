// Blackhole device abstraction
// tt-kmd ioctl interface, TLB constants, and Tensix tile register addresses.
//

#ifndef TT_BAREMETAL_BH_DEVICE_H
#define TT_BAREMETAL_BH_DEVICE_H

#include <stddef.h>
#include <stdint.h>

// --------------------------------------------------------------------------
// tt-kmd ioctl interface
// --------------------------------------------------------------------------

#define TENSTORRENT_IOCTL_GET_DEVICE_INFO  0xFA00
#define TENSTORRENT_IOCTL_QUERY_MAPPINGS   0xFA02
#define TENSTORRENT_IOCTL_ALLOCATE_TLB     0xFA0B
#define TENSTORRENT_IOCTL_SET_NOC_CLEANUP  0xFA0E

struct tenstorrent_get_device_info_in  { uint32_t output_size_bytes; };
struct tenstorrent_get_device_info_out {
    uint32_t output_size_bytes;
    uint16_t vendor_id, device_id;
    uint16_t subsystem_vendor_id, subsystem_id;
    uint16_t bus_dev_fn;
    uint16_t max_dma_buf_size_log2;
    uint16_t pci_domain;
};
struct tenstorrent_get_device_info {
    struct tenstorrent_get_device_info_in  in;
    struct tenstorrent_get_device_info_out out;
};

#define TENSTORRENT_MAPPING_RESOURCE0_UC 1

struct tenstorrent_mapping {
    uint32_t mapping_id;
    uint32_t reserved;
    uint64_t mapping_base;
    uint64_t mapping_size;
};

struct tenstorrent_allocate_tlb_in  { uint64_t size, reserved; };
struct tenstorrent_allocate_tlb_out {
    uint32_t id, reserved0;
    uint64_t mmap_offset_uc, mmap_offset_wc, reserved1;
};
struct tenstorrent_allocate_tlb {
    struct tenstorrent_allocate_tlb_in  in;
    struct tenstorrent_allocate_tlb_out out;
};

struct tenstorrent_set_noc_cleanup {
    uint32_t argsz, flags;
    uint8_t  enabled, x, y, noc;
    uint32_t reserved0;
    uint64_t addr, data;
};

// --------------------------------------------------------------------------
// PCI / TLB constants
// --------------------------------------------------------------------------

#define PCI_VENDOR_ID_TENSTORRENT  0x1E52
#define PCI_DEVICE_ID_BLACKHOLE    0xB140

#define TLB_CONFIG_ADDR            0x1FC00000
#define TLB_CONFIG_STRIDE_ADDR     0x1FC009D8
#define TLB_CONFIG_ADDR_END        0x1FC00A58
#define TLB_2M_SIZE  (1u << 21)

typedef struct bh_device {
    int      fd;
    uint32_t tlb_cfg[2];
    volatile uint32_t *tlb_reconfigure;
    char    *tlb;
    size_t   total_mmap_size;
} bh_device_t;

// --------------------------------------------------------------------------
// Tensix tile register addresses (!!! tile-local address space)
// --------------------------------------------------------------------------

#define SOFT_RESET_ADDR       0xFFB121B0
#define SOFT_RESET_SCALAR_UNIT  (1u << 9)

#define SOFT_RESET_BRISC      (1u << 11)
#define SOFT_RESET_TRISC0     (1u << 12)
#define SOFT_RESET_TRISC1     (1u << 13)
#define SOFT_RESET_TRISC2     (1u << 14)
#define SOFT_RESET_NCRISC     (1u << 18)
#define SOFT_RESET_ALL_RISCV  (SOFT_RESET_BRISC | SOFT_RESET_TRISC0 | \
                               SOFT_RESET_TRISC1 | SOFT_RESET_TRISC2 | SOFT_RESET_NCRISC)

#define INSTRN_BUF_CTRL0_ADDR  0xFFB120A0
#define INSTRN_BUF_CTRL1_ADDR  0xFFB120A4
#define INSTRN_BUF_STATUS_ADDR 0xFFB1209C

#define TRISC0_RESET_PC               0x6000u
#define TRISC1_RESET_PC               0xA000u
#define TRISC2_RESET_PC               0xE000u
#define TRISC_RESET_PC_OVERRIDE_ADDR  0xFFB12234
#define TRISC0_RESET_PC_ADDR          0xFFB12228
#define TRISC_RESET_PC_OVERRIDE_BIT0  (1u << 0)

#define INSTRN_BUF_BASE   0xFFE40000
#define INSTRN1_BUF_BASE  0xFFE50000
#define INSTRN2_BUF_BASE  0xFFE60000

// --------------------------------------------------------------------------
// API
// --------------------------------------------------------------------------

bh_device_t *bh_device_open(const char *path);
void         bh_device_close(bh_device_t *dev);
void         bh_set_tlb_xy(bh_device_t *dev, unsigned x, unsigned y);
char        *bh_set_tlb_addr(bh_device_t *dev, uint64_t addr);

void         bh_tlb_write_u32(bh_device_t *dev, uint64_t addr, uint32_t val);
uint32_t     bh_tlb_read_u32(bh_device_t *dev, uint64_t addr);
uint64_t     bh_host_nanos(void);

#endif // TT_BAREMETAL_BH_DEVICE_H
